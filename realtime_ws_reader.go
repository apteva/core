package core

import (
	"io"
	"net"

	"github.com/gobwas/ws"
	"github.com/gobwas/ws/wsutil"
)

// readRealtimeServerData returns the provider's next data message.
//
// wsutil.ReadServerData answers pings by writing to the connection from the
// reading goroutine. A WebSocket frame is written as a separate header and
// payload, so such a pong can land inside a frame the session writer is
// sending, and it also inherits whatever expired deadline the last write left
// behind. Here replies join the writer's queue, so one goroutine owns every
// byte written. A full queue drops the pong: the next ping gets an answer.
func readRealtimeServerData(conn net.Conn, queue func(realtimeOutboundFrame) error) ([]byte, ws.OpCode, error) {
	control := func(header ws.Header, payload io.Reader) error {
		data, err := io.ReadAll(io.LimitReader(payload, header.Length))
		if err != nil {
			return err
		}
		switch header.OpCode {
		case ws.OpPing:
			_ = queue(realtimeOutboundFrame{op: ws.OpPong, data: data})
		case ws.OpClose:
			if len(data) == 0 {
				return wsutil.ClosedError{Code: ws.StatusNoStatusRcvd}
			}
			code, reason := ws.ParseCloseFrameData(data)
			if err := ws.CheckCloseFrameData(code, reason); err != nil {
				return err
			}
			// The caller closes the connection as soon as this returns.
			return wsutil.ClosedError{Code: code, Reason: reason}
		}
		return nil
	}
	reader := wsutil.Reader{Source: conn, State: ws.StateClientSide, CheckUTF8: true, OnIntermediate: control}
	for {
		header, err := reader.NextFrame()
		if err != nil {
			return nil, 0, err
		}
		if header.OpCode.IsControl() {
			if err := control(header, &reader); err != nil {
				return nil, 0, err
			}
			continue
		}
		data, err := io.ReadAll(&reader)
		return data, header.OpCode, err
	}
}
