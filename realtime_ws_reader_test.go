package core

import (
	"bytes"
	"errors"
	"io"
	"net"
	"sync"
	"testing"
	"time"

	"github.com/gobwas/ws"
	"github.com/gobwas/ws/wsutil"
)

// pingDuringWriteConn delivers a server ping while the client is between the
// header and the payload of an outbound frame.
type pingDuringWriteConn struct {
	net.Conn
	mu       sync.Mutex
	incoming *bytes.Reader
	out      bytes.Buffer
	started  chan struct{}
	once     sync.Once
	closed   chan struct{}
	closing  sync.Once
}

func (c *pingDuringWriteConn) Read(p []byte) (int, error) {
	<-c.started
	if n, err := c.incoming.Read(p); err == nil {
		return n, nil
	}
	<-c.closed
	return 0, io.EOF
}
func (c *pingDuringWriteConn) Write(p []byte) (int, error) {
	c.mu.Lock()
	n, err := c.out.Write(p)
	c.mu.Unlock()
	c.once.Do(func() { close(c.started); time.Sleep(60 * time.Millisecond) })
	return n, err
}
func (c *pingDuringWriteConn) Close() error                     { c.closing.Do(func() { close(c.closed) }); return nil }
func (c *pingDuringWriteConn) SetWriteDeadline(time.Time) error { return nil }

func TestRealtimePongNeverSplitsAnOutboundFrame(t *testing.T) {
	base := func(conn net.Conn) *openaiRealtimeSession {
		return &openaiRealtimeSession{conn: conn, events: make(chan RealtimeEvent, 16), outbox: make(chan realtimeOutboundFrame, 16), done: make(chan struct{}), itemPhases: map[string]string{}}
	}
	for name, start := range map[string]func(net.Conn) (func(realtimeOutboundFrame) error, func() error){
		"openai": func(conn net.Conn) (func(realtimeOutboundFrame) error, func() error) {
			s := base(conn)
			s.lifecycle.start(s.events, s.readLoop, s.writeLoop)
			return s.enqueueFrame, s.Close
		},
		"live": func(conn net.Conn) (func(realtimeOutboundFrame) error, func() error) {
			s := &openaiLiveSession{openaiRealtimeSession: base(conn), ready: make(chan error, 1)}
			s.lifecycle.start(s.events, s.readLiveLoop, s.writeLoop)
			return s.enqueueFrame, s.Close
		},
		"phonic": func(conn net.Conn) (func(realtimeOutboundFrame) error, func() error) {
			s := &phonicSession{openaiRealtimeSession: base(conn)}
			s.lifecycle.start(s.events, s.readPhonic, s.writeLoop)
			return s.enqueueFrame, s.Close
		},
		"google": func(conn net.Conn) (func(realtimeOutboundFrame) error, func() error) {
			s := &googleRealtimeSession{conn: conn, events: make(chan RealtimeEvent, 16), outbox: make(chan realtimeOutboundFrame, 16), done: make(chan struct{}), ready: make(chan error, 1), callNames: map[string]string{}}
			s.lifecycle.start(s.events, s.readLoop, s.writeLoop)
			return s.enqueueFrame, s.Close
		},
	} {
		t.Run(name, func(t *testing.T) {
			var ping bytes.Buffer
			if err := wsutil.WriteServerMessage(&ping, ws.OpPing, []byte("beat")); err != nil {
				t.Fatal(err)
			}
			conn := &pingDuringWriteConn{incoming: bytes.NewReader(ping.Bytes()), started: make(chan struct{}), closed: make(chan struct{})}
			enqueue, closeSession := start(conn)
			defer closeSession()
			if err := enqueue(realtimeOutboundFrame{op: ws.OpText, data: []byte(`{"type":"input"}`)}); err != nil {
				t.Fatal(err)
			}
			time.Sleep(150 * time.Millisecond)
			conn.mu.Lock()
			wire := bytes.NewReader(append([]byte(nil), conn.out.Bytes()...))
			conn.mu.Unlock()
			first, err := ws.ReadFrame(wire)
			if err != nil || first.Header.OpCode != ws.OpText || string(ws.UnmaskFrame(first).Payload) != `{"type":"input"}` {
				t.Fatalf("outbound frame corrupted: %v %+v", err, first)
			}
			second, err := ws.ReadFrame(wire)
			if err != nil || second.Header.OpCode != ws.OpPong || string(ws.UnmaskFrame(second).Payload) != "beat" {
				t.Fatalf("pong missing or corrupted: %v %+v", err, second)
			}
		})
	}
}

func TestRealtimeServerCloseKeepsCodeAndReason(t *testing.T) {
	client, server := net.Pipe()
	defer client.Close()
	defer server.Close()
	go func() { _ = wsutil.WriteServerMessage(server, ws.OpClose, ws.NewCloseFrameBody(1011, "try later")) }()
	_, _, err := readRealtimeServerData(client, func(realtimeOutboundFrame) error { return nil })
	var closed wsutil.ClosedError
	if !errors.As(err, &closed) || closed.Code != 1011 || closed.Reason != "try later" {
		t.Fatalf("close = %v", err)
	}
}
