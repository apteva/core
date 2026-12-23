package core

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gobwas/ws"
	"github.com/gobwas/ws/wsutil"
)

const (
	maxRealtimeAudioFrameBytes       = 1 << 20
	realtimeBridgeWriteTimeout       = 15 * time.Second
	realtimeBridgeCloseHandshakeWait = 250 * time.Millisecond
	// A replacement bridge waits at most this long for the previous writer to
	// stop reading the shared output channel.
	realtimeBridgeReplaceWait = 500 * time.Millisecond
)

// realtimeAudioBridge holds the in-memory mapping between a
// single-use audio token (handed out at realtime-spawn time) and
// the audio channels of the corresponding realtime thread.
//
// External callers (the telephony sidecar, a browser WebRTC bridge,
// future signal sources) connect to GET /realtime/audio with
// ?thread=X&token=Y, the handler resolves the channels, and
// shuffles binary frames in both directions.
//
// Tokens are valid until first use; the handler unregisters on
// connect so a leaked token can't reattach later. Expiry is bounded
// by a coarse 5-minute timeout for unused tokens — if no bridge
// connects within that window, the realtime thread spins without
// audio. Realtime threads survive without an audio bridge (text-only
// fallback) — the WebSocket connection is optional, not required.

type audioBridgeRegistration struct {
	threadID string
	audioIn  chan []byte             // bridge writes here (caller → model)
	audioOut chan RealtimeAudioFrame // bridge reads here (model → caller)
	control  chan string             // low-volume JSON/text playback controls
	created  time.Time
}

var (
	audioBridgeMu    sync.Mutex
	audioBridgeByTok = map[string]*audioBridgeRegistration{}
	audioBridgeLive  = map[string]*audioBridgeConnection{}
	audioBridgeTTL   = 5 * time.Minute
	// Exactly one bridge writer reads a thread's output channel. Keyed by the
	// channel itself so a renamed thread or a renewed token keeps one owner.
	audioBridgeOutputs = map[chan RealtimeAudioFrame]*audioBridgeConnection{}
	// Frames an outgoing writer received but never wrote, handed in order to
	// the next owner before it reads the channel.
	audioBridgeCarried = map[chan RealtimeAudioFrame][]RealtimeAudioFrame{}
	audioOutputGates   = map[chan RealtimeAudioFrame]*audioOutputGate{}
)

// audioOutputGate orders a producer-side drain against the bridge writer.
// The drain holds mu while it empties the channel and parks the frames it
// keeps in requeue; the writer takes mu after every receive and writes the
// parked frames and its own frame in seq order. A frame received mid-drain
// therefore waits for the drain and can never overtake earlier audio.
type audioOutputGate struct {
	mu      sync.Mutex
	requeue []RealtimeAudioFrame
}

func audioOutputGateFor(output chan RealtimeAudioFrame) *audioOutputGate {
	audioBridgeMu.Lock()
	defer audioBridgeMu.Unlock()
	gate := audioOutputGates[output]
	if gate == nil {
		gate = &audioOutputGate{}
		audioOutputGates[output] = gate
	}
	return gate
}

// takeOrderedAudio returns parked frames plus a received one in seq order.
// A wake marker only signals that frames were parked.
func takeOrderedAudio(output chan RealtimeAudioFrame, received RealtimeAudioFrame) []RealtimeAudioFrame {
	gate := audioOutputGateFor(output)
	gate.mu.Lock()
	batch := gate.requeue
	gate.requeue = nil
	gate.mu.Unlock()
	if !received.wake {
		batch = append(batch, received)
	}
	sort.SliceStable(batch, func(i, j int) bool { return batch[i].seq < batch[j].seq })
	return batch
}

type audioBridgeConnection struct {
	thread   string // current thread ID, guarded by audioBridgeMu
	cancel   context.CancelCauseFunc
	socket   *realtimeBridgeSocket
	output   chan RealtimeAudioFrame
	released chan struct{} // closed once this writer stops reading output
	reading  bool          // guarded by audioBridgeMu
}

// threadID follows renames, so receipts and the final disconnect reach the
// thread this bridge serves and not a later one that took its old name.
func (live *audioBridgeConnection) threadID() string {
	audioBridgeMu.Lock()
	defer audioBridgeMu.Unlock()
	return live.thread
}

func audioBridgeAttached(threadID string) bool {
	audioBridgeMu.Lock()
	defer audioBridgeMu.Unlock()
	return audioBridgeLive[threadID] != nil
}

// acquireAudioBridgeOutput makes live the only writer for its output channel.
// A previous owner is abandoned (in-flight writes abort at once) and given a
// bounded opportunity to release the channel; its carried frames come first.
func acquireAudioBridgeOutput(live *audioBridgeConnection) []RealtimeAudioFrame {
	if live.output == nil {
		return nil
	}
	audioBridgeMu.Lock()
	previous := audioBridgeOutputs[live.output]
	audioBridgeOutputs[live.output] = live
	audioBridgeMu.Unlock()
	if previous != nil && previous != live {
		// Cancel first so any writer that observes the abandoned flag also sees
		// the replacement as its context cause.
		previous.cancel(newRealtimeBridgeEnd(
			"core", "close", ws.StatusGoingAway,
			"audio bridge replaced", "replaced", true,
		))
		previous.socket.abandon()
		timer := time.NewTimer(realtimeBridgeReplaceWait)
		select {
		case <-previous.released:
		case <-timer.C:
		}
		timer.Stop()
	}
	audioBridgeMu.Lock()
	carried := audioBridgeCarried[live.output]
	delete(audioBridgeCarried, live.output)
	live.reading = true
	audioBridgeMu.Unlock()
	return carried
}

// carryAudioBridgeFrame keeps an unwritten frame for the next owner. Once a
// successor is already streaming, the older frame would play out of order.
func carryAudioBridgeFrame(live *audioBridgeConnection, frame RealtimeAudioFrame) {
	audioBridgeMu.Lock()
	owner := audioBridgeOutputs[live.output]
	if live.output == nil || owner != nil && owner != live && owner.reading {
		audioBridgeMu.Unlock()
		frame.written(false)
		return
	}
	audioBridgeCarried[live.output] = append(audioBridgeCarried[live.output], frame)
	audioBridgeMu.Unlock()
}

// releaseAudioBridgeOutput reports whether live was still the output owner.
// A replaced bridge must not report the thread's bridge as disconnected.
func releaseAudioBridgeOutput(live *audioBridgeConnection) bool {
	if live.output == nil {
		return true
	}
	audioBridgeMu.Lock()
	defer audioBridgeMu.Unlock()
	if audioBridgeOutputs[live.output] != live {
		return false
	}
	delete(audioBridgeOutputs, live.output)
	return true
}

func discardCarriedAudio(output chan RealtimeAudioFrame) {
	if output == nil {
		return
	}
	audioBridgeMu.Lock()
	carried := audioBridgeCarried[output]
	delete(audioBridgeCarried, output)
	gate := audioOutputGates[output]
	delete(audioOutputGates, output)
	audioBridgeMu.Unlock()
	if gate != nil {
		gate.mu.Lock()
		carried = append(carried, gate.requeue...)
		gate.requeue = nil
		gate.mu.Unlock()
	}
	for _, frame := range carried {
		frame.written(false)
	}
}

// realtimeBridgeDisconnectData is deliberately provider-neutral. The audio
// bridge is shared by browser, telephony, and future realtime transports, so
// its terminal telemetry describes the WebSocket boundary rather than a
// provider-specific session.
type realtimeBridgeDisconnectData struct {
	Initiator   string `json:"initiator"`
	Operation   string `json:"operation"`
	CloseCode   int    `json:"close_code"`
	CloseReason string `json:"close_reason"`
	ErrorClass  string `json:"error_class"`
	ConnectedMS int64  `json:"connected_ms"`
	Normal      bool   `json:"normal"`
}

type realtimeBridgeEnd struct {
	data realtimeBridgeDisconnectData
}

func (e *realtimeBridgeEnd) Error() string {
	if e == nil {
		return "realtime audio bridge ended"
	}
	if e.data.CloseReason != "" {
		return e.data.CloseReason
	}
	return "realtime audio bridge ended"
}

type realtimeBridgeControlError struct {
	op  ws.OpCode
	err error
}

func (e *realtimeBridgeControlError) Error() string { return e.err.Error() }
func (e *realtimeBridgeControlError) Unwrap() error { return e.err }

// realtimeBridgeSocket serializes every complete WebSocket write. net.Conn
// permits concurrent Write calls, but a WebSocket frame is written as a
// separate header and payload. Without this lock a reader-generated pong can
// land between an outbound audio frame's header and payload.
type realtimeBridgeSocket struct {
	window realtimePlaybackWindow
	conn   net.Conn

	writeMu      sync.Mutex
	closeSent    bool
	writeTimeout time.Duration
	readyOnce    sync.Once
	// abandoned is set when a replacement bridge takes the output. Every write
	// checks it after setting its deadline, and abandon forces the deadline to
	// now, so an in-flight write aborts and no later write can start.
	abandoned atomic.Bool
}

func (s *realtimeBridgeSocket) abandon() {
	if s == nil {
		return
	}
	s.abandoned.Store(true)
	if s.conn != nil {
		_ = s.conn.SetWriteDeadline(time.Now())
	}
}

func (s *realtimeBridgeSocket) writeBudget() time.Duration {
	if s.writeTimeout > 0 {
		return s.writeTimeout
	}
	return realtimeBridgeWriteTimeout
}

func (s *realtimeBridgeSocket) writeAudio(metadata, audio []byte) error {
	_, err := s.writePlaybackAudio(metadata, audio, nil)
	return err
}

func (s *realtimeBridgeSocket) writePlaybackAudio(metadata, audio []byte, cancelled func() bool) (bool, error) {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if cancelled != nil && cancelled() {
		return false, nil
	}
	if s.closeSent {
		return false, net.ErrClosed
	}
	if err := s.conn.SetWriteDeadline(time.Now().Add(s.writeBudget())); err != nil {
		return false, err
	}
	if s.abandoned.Load() {
		return false, net.ErrClosed
	}
	// Keep metadata and its audio frame adjacent. Control frames may legally
	// occur between data frames, but the bridge's application protocol treats
	// this pair as one unit.
	if err := wsutil.WriteServerMessage(s.conn, ws.OpText, metadata); err != nil {
		return false, err
	}
	err := wsutil.WriteServerBinary(s.conn, audio)
	return err == nil, err
}

func (s *realtimeBridgeSocket) writeText(payload []byte) error {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if s.closeSent {
		return net.ErrClosed
	}
	if err := s.conn.SetWriteDeadline(time.Now().Add(s.writeBudget())); err != nil {
		return err
	}
	if s.abandoned.Load() {
		return net.ErrClosed
	}
	return wsutil.WriteServerMessage(s.conn, ws.OpText, payload)
}

func (s *realtimeBridgeSocket) writeClose(code ws.StatusCode, reason string) error {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if s.closeSent {
		return nil
	}
	if err := s.conn.SetWriteDeadline(time.Now().Add(s.writeBudget())); err != nil {
		return err
	}
	if s.abandoned.Load() {
		return net.ErrClosed
	}
	if err := wsutil.WriteServerMessage(s.conn, ws.OpClose, ws.NewCloseFrameBody(code, reason)); err != nil {
		return err
	}
	s.closeSent = true
	return nil
}

func (s *realtimeBridgeSocket) hasSentClose() bool {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	return s.closeSent
}

// handleControl holds the same complete-frame lock as audio and metadata
// writes. ControlFrameHandler writes pong and close responses directly to its
// destination, so passing the raw connection without this boundary is unsafe.
func (s *realtimeBridgeSocket) handleControl(header ws.Header, reader io.Reader) error {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()

	if header.OpCode == ws.OpClose && s.closeSent {
		// We initiated the close handshake. Consume and validate the peer's
		// response without sending a second close frame.
		return &realtimeBridgeControlError{op: header.OpCode, err: readRealtimeBridgePeerClose(header, reader)}
	}
	if s.closeSent {
		// No frames other than Close are meaningful after our close frame.
		_, err := io.CopyN(io.Discard, reader, header.Length)
		if err != nil {
			return &realtimeBridgeControlError{op: header.OpCode, err: err}
		}
		return nil
	}
	if err := s.conn.SetWriteDeadline(time.Now().Add(s.writeBudget())); err != nil {
		return &realtimeBridgeControlError{op: header.OpCode, err: err}
	}
	if s.abandoned.Load() {
		return &realtimeBridgeControlError{op: header.OpCode, err: net.ErrClosed}
	}
	err := wsutil.ControlFrameHandler(s.conn, ws.StateServerSide)(header, reader)
	if header.OpCode == ws.OpClose {
		// A valid peer Close is answered inside ControlFrameHandler. Protocol
		// failures also attempt a protocol-error close, so no later writer
		// should emit application data on this connection.
		s.closeSent = true
	}
	if err != nil {
		return &realtimeBridgeControlError{op: header.OpCode, err: err}
	}
	return nil
}

func readRealtimeBridgePeerClose(header ws.Header, reader io.Reader) error {
	if header.Length == 0 {
		return wsutil.ClosedError{Code: ws.StatusNoStatusRcvd}
	}
	payload := make([]byte, header.Length)
	if _, err := io.ReadFull(reader, payload); err != nil {
		return err
	}
	code, reason := ws.ParseCloseFrameData(payload)
	if err := ws.CheckCloseFrameData(code, reason); err != nil {
		return err
	}
	return wsutil.ClosedError{Code: code, Reason: reason}
}

// generateAudioToken returns a 32-hex-char random token. Cryptographic
// randomness — single-use, but still worth not being guessable.
func generateAudioToken() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

// registerAudioBridge stashes the channels under a freshly-generated
// token and returns the token. Sweeps any tokens older than TTL so
// the map doesn't grow unbounded if callers never connect.
func registerAudioBridge(threadID string, audioIn chan []byte, audioOut chan RealtimeAudioFrame, control chan string) string {
	audioBridgeMu.Lock()
	defer audioBridgeMu.Unlock()
	now := time.Now()
	for tok, reg := range audioBridgeByTok {
		if now.Sub(reg.created) > audioBridgeTTL {
			delete(audioBridgeByTok, tok)
		}
	}
	tok := generateAudioToken()
	audioBridgeByTok[tok] = &audioBridgeRegistration{
		threadID: threadID,
		audioIn:  audioIn,
		audioOut: audioOut,
		control:  control,
		created:  now,
	}
	return tok
}

// renewAudioBridge invalidates every unused token and any live bridge for the
// thread, then mints a fresh single-use token over the same long-lived audio
// channels. The realtime provider session and transcript stay intact while a
// browser changes network or wakes from sleep.
func renewAudioBridge(threadID string, audioIn chan []byte, audioOut chan RealtimeAudioFrame, control chan string) string {
	unregisterAudioBridge(threadID)
	return registerAudioBridge(threadID, audioIn, audioOut, control)
}

// unregisterAudioBridge removes any registrations bound to threadID.
// Used when a realtime spawn fails post-token-issuance, or when the
// thread is killed before a bridge connected.
func unregisterAudioBridge(threadID string, completionReason ...string) {
	reason := "audio bridge unregistered"
	if len(completionReason) > 0 && (completionReason[0] == "realtime conversation completed" || completionReason[0] == "realtime completion timed out") {
		reason = completionReason[0]
	}
	audioBridgeMu.Lock()
	for tok, reg := range audioBridgeByTok {
		if reg.threadID == threadID {
			delete(audioBridgeByTok, tok)
		}
	}
	live := audioBridgeLive[threadID]
	delete(audioBridgeLive, threadID)
	audioBridgeMu.Unlock()
	if live != nil {
		discardCarriedAudio(live.output)
		live.cancel(newRealtimeBridgeEnd(
			"core", "close", ws.StatusNormalClosure,
			reason, "", true,
		))
	}
}

func renameAudioBridgeThread(oldID, newID string) {
	audioBridgeMu.Lock()
	defer audioBridgeMu.Unlock()
	for _, reg := range audioBridgeByTok {
		if reg.threadID == oldID {
			reg.threadID = newID
		}
	}
	if live := audioBridgeLive[oldID]; live != nil {
		delete(audioBridgeLive, oldID)
		audioBridgeLive[newID] = live
	}
	for _, output := range audioBridgeOutputs {
		if output.thread == oldID {
			output.thread = newID
		}
	}
}

// claimAudioBridge atomically pops a registration by token. Returns
// the channels (and thread id) or an error. Single-use: the second
// caller for the same token gets ErrAudioTokenUnknown.
func claimAudioBridge(token string) (*audioBridgeRegistration, error) {
	audioBridgeMu.Lock()
	defer audioBridgeMu.Unlock()
	reg, ok := audioBridgeByTok[token]
	if !ok {
		return nil, errAudioTokenUnknown
	}
	delete(audioBridgeByTok, token)
	if time.Since(reg.created) > audioBridgeTTL {
		return nil, errAudioTokenExpired
	}
	return reg, nil
}

func peekAudioBridge(token string) (*audioBridgeRegistration, error) {
	audioBridgeMu.Lock()
	defer audioBridgeMu.Unlock()
	reg, ok := audioBridgeByTok[token]
	if !ok {
		return nil, errAudioTokenUnknown
	}
	if time.Since(reg.created) > audioBridgeTTL {
		delete(audioBridgeByTok, token)
		return nil, errAudioTokenExpired
	}
	return reg, nil
}

var (
	errAudioTokenUnknown = errors.New("audio token unknown or already used")
	errAudioTokenExpired = errors.New("audio token expired")
)

func newRealtimeBridgeEnd(
	initiator, operation string,
	closeCode ws.StatusCode,
	reason, errorClass string,
	normal bool,
) *realtimeBridgeEnd {
	return &realtimeBridgeEnd{data: realtimeBridgeDisconnectData{
		Initiator:   initiator,
		Operation:   operation,
		CloseCode:   int(closeCode),
		CloseReason: reason,
		ErrorClass:  errorClass,
		Normal:      normal,
	}}
}

func classifyRealtimeBridgeError(initiator, operation string, err error) *realtimeBridgeEnd {
	if err == nil {
		return newRealtimeBridgeEnd(
			initiator, operation, ws.StatusNormalClosure,
			"audio bridge closed", "", true,
		)
	}
	var terminal *realtimeBridgeEnd
	if errors.As(err, &terminal) {
		return terminal
	}
	var controlErr *realtimeBridgeControlError
	if errors.As(err, &controlErr) {
		switch controlErr.op {
		case ws.OpPing:
			operation = "pong"
		case ws.OpPong:
			operation = "ping"
		case ws.OpClose:
			operation = "close"
		}
	}
	var closed wsutil.ClosedError
	if errors.As(err, &closed) {
		normal := closed.Code == ws.StatusNormalClosure || closed.Code == ws.StatusGoingAway ||
			closed.Code == ws.StatusNoStatusRcvd
		return newRealtimeBridgeEnd(
			"client", "close", closed.Code, closed.Reason, "", normal,
		)
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return newRealtimeBridgeEnd(
			"context", operation, ws.StatusGoingAway,
			err.Error(), "context_cancelled", false,
		)
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return newRealtimeBridgeEnd(
			initiator, operation, ws.StatusAbnormalClosure,
			err.Error(), "timeout", false,
		)
	}
	if errors.Is(err, io.EOF) || errors.Is(err, net.ErrClosed) {
		return newRealtimeBridgeEnd(
			initiator, operation, ws.StatusAbnormalClosure,
			err.Error(), "eof", false,
		)
	}
	return newRealtimeBridgeEnd(
		initiator, operation, ws.StatusProtocolError,
		err.Error(), "protocol", false,
	)
}

func realtimeBridgeCloseCode(end *realtimeBridgeEnd) ws.StatusCode {
	if end == nil {
		return ws.StatusNormalClosure
	}
	code := ws.StatusCode(end.data.CloseCode)
	switch code {
	case ws.StatusNormalClosure,
		ws.StatusGoingAway,
		ws.StatusProtocolError,
		ws.StatusUnsupportedData,
		ws.StatusInvalidFramePayloadData,
		ws.StatusPolicyViolation,
		ws.StatusMessageTooBig,
		ws.StatusInternalServerError:
		return code
	default:
		return ws.StatusInternalServerError
	}
}

func realtimeBridgeShouldSendClose(end *realtimeBridgeEnd) bool {
	if end == nil {
		return true
	}
	if end.data.Operation == "write" || end.data.ErrorClass == "eof" {
		return false
	}
	return true
}

// realtimeAudioHandler is the HTTP handler for GET /realtime/audio.
// Performs the WebSocket upgrade, resolves the token, then runs coordinated
// read and write paths that shuttle binary frames between the WS and the
// thread's audio channels. PCM16 over the wire — no transcoding happens here;
// that's the bridge's (caller's) job.
//
// Closing the WS or killing the thread unwinds the pair: the read
// side returns an error, the write side stops on the audioOut channel
// closing, and the handler returns.
func (a *APIServer) realtimeAudioHandler(w http.ResponseWriter, r *http.Request) {
	thread := r.URL.Query().Get("thread")
	token := r.URL.Query().Get("token")
	if thread == "" || token == "" {
		http.Error(w, "thread and token query params required", http.StatusBadRequest)
		return
	}
	reg, err := peekAudioBridge(token)
	if err != nil {
		http.Error(w, err.Error(), http.StatusForbidden)
		return
	}
	if reg.threadID != thread {
		http.Error(w, "token does not match thread", http.StatusForbidden)
		return
	}

	if r.URL.Query().Get("audio_protocol") != "1" && a.thinker != nil && a.thinker.threads != nil {
		_, managed := a.thinker.threads.findManagedThread(thread)
		if managed != nil && managed.Realtime != nil && managed.Realtime.opts.OutputConfig.Media.format() != AudioPCM16 {
			http.Error(w, "negotiated audio protocol required", http.StatusBadRequest)
			return
		}
	}
	contract := a.realtimeRendererContract(thread, r)
	if contract != "" {
		w.Header().Set(realtimeAudioSessionHeader, contract)
	}
	upgrader := ws.HTTPUpgrader{}
	if contract != "" {
		upgrader.Header = http.Header{realtimeAudioSessionHeader: {contract}}
	}
	conn, _, _, err := upgrader.Upgrade(r, w)
	if err != nil {
		logMsg("REALTIME-AUDIO", fmt.Sprintf("upgrade failed for thread=%s: %v", thread, err))
		return
	}
	reg, err = claimAudioBridge(token)
	if err != nil {
		_ = conn.Close()
		return
	}
	var providerStates <-chan struct{}
	var providerStateSource *RealtimeThinker
	if contract != "" && a.thinker != nil && a.thinker.threads != nil {
		_, t := a.thinker.threads.findManagedThread(thread)
		if t != nil && t.Realtime != nil {
			providerStateSource = t.Realtime
			providerStates = t.Realtime.providerStateWake
			t.Realtime.wakeProviderState()
		}
	}
	connectedAt := time.Now()
	socket := &realtimeBridgeSocket{conn: conn}
	socket.window.bytesPerSecond = realtimePCMBytesPerSecond
	if providerStateSource != nil {
		socket.window.bytesPerSecond = providerStateSource.outputRate()
	}
	if contract != "" {
		socket.writeTimeout = realtimeLiveBridgeWriteTimeout
	}
	logMsg("REALTIME-AUDIO", fmt.Sprintf("bridge connected for thread=%s", thread))
	if contract == "" && a.thinker != nil && a.thinker.threads != nil {
		a.thinker.threads.realtimeBridgeConnected(thread)
	}
	bridgeMedia := RealtimeMediaConfig{}
	if providerStateSource != nil {
		bridgeMedia = providerStateSource.opts.OutputConfig.Media
	}
	if a.thinker != nil && a.thinker.telemetry != nil {
		a.thinker.telemetry.Emit("realtime.bridge_connected", thread, map[string]any{
			"encoding": bridgeMedia.format(), "sample_rate": bridgeMedia.rate(), "channels": 1,
		})
	}

	// The handler owns application writes while the reader handles inbound
	// frames. Both paths share realtimeBridgeSocket, which serializes entire
	// WebSocket frames (including reader-generated pong and close responses).
	ctx, cancel := context.WithCancelCause(r.Context())
	live := &audioBridgeConnection{thread: thread, cancel: cancel, socket: socket, output: reg.audioOut, released: make(chan struct{})}
	audioBridgeMu.Lock()
	audioBridgeLive[thread] = live
	audioBridgeMu.Unlock()

	readerDone := make(chan struct{})
	go func() {
		defer close(readerDone)
		if readErr := runRealtimeAudioBridgeReader(ctx, socket, reg, a, live.threadID); readErr != nil {
			end := classifyRealtimeBridgeError("client", "read", readErr)
			logMsg("REALTIME-AUDIO", fmt.Sprintf(
				"read end for thread=%s operation=%s class=%s: %v",
				live.threadID(), end.data.Operation, end.data.ErrorClass, readErr,
			))
			cancel(end)
		}
	}()

	writeControl := func(control string) error {
		payload := realtimePlaybackControlPayload(control)
		if err := socket.writeText(payload); err != nil {
			return err
		}
		var message struct {
			Type        string `json:"type"`
			ItemID      string `json:"item_id"`
			RequestedAt int64  `json:"requested_at_ms"`
		}
		if json.Unmarshal(payload, &message) == nil && message.Type == "interrupt" && a.thinker != nil && a.thinker.telemetry != nil {
			var delay any
			if message.RequestedAt > 0 {
				elapsed := time.Now().UnixMilli() - message.RequestedAt
				if elapsed < 0 {
					elapsed = 0
				}
				delay = elapsed
			}
			a.thinker.telemetry.Emit("realtime.playback_clear_sent", live.threadID(), map[string]any{"item_id": message.ItemID, "interrupt_to_bridge_clear_ms": delay, "playback_clear_confirmed": false})
		}
		return nil
	}
	var termination *realtimeBridgeEnd
	// writeFrame returns false once the bridge must stop. A frame this writer
	// could not start because the bridge is ending is carried, in order, to the
	// next owner of the output channel instead of being lost.
	writeFrame := func(frame RealtimeAudioFrame) bool {
		if ctx.Err() != nil || socket.abandoned.Load() {
			carryAudioBridgeFrame(live, frame)
			termination = classifyRealtimeBridgeError("context", "close", context.Cause(ctx))
			return false
		}
		// A new playback may win select while an older clear is already queued.
		// Flush those controls before writing this frame, including for legacy players.
	flushControls:
		for {
			select {
			case control, ok := <-reg.control:
				if !ok {
					reg.control = nil
					break flushControls
				}
				if err := writeControl(control); err != nil {
					frame.written(false)
					termination = classifyRealtimeBridgeError("core", "write", err)
					cancel(termination)
					return false
				}
			default:
				break flushControls
			}
		}
		frame.timing.outputWait(frame.ResponseID, frame.ItemID, frame.queuedAt)
		written, err := socket.writeFlowControlledAudio(ctx, frame, func() error {
			for {
				select {
				case control, ok := <-reg.control:
					if !ok {
						reg.control = nil
						return nil
					}
					if err := writeControl(control); err != nil {
						return err
					}
				case <-providerStates:
					if err := writeControl(providerStateSource.providerStateControl()); err != nil {
						return err
					}
				default:
					return nil
				}
			}
		})
		if err != nil {
			if written == 0 && (ctx.Err() != nil || socket.abandoned.Load()) {
				carryAudioBridgeFrame(live, frame)
			} else {
				frame.timing.writtenBytes(frame.ResponseID, frame.ItemID, time.Now(), len(frame.Audio), written)
				frame.writtenBytes(written)
			}
			logMsg("REALTIME-AUDIO", fmt.Sprintf("write end for thread=%s: %v", live.threadID(), err))
			termination = classifyRealtimeBridgeError("core", "write", err)
			if ctx.Err() != nil {
				termination = classifyRealtimeBridgeError("context", "close", context.Cause(ctx))
			}
			cancel(termination)
			return false
		}
		frame.timing.writtenBytes(frame.ResponseID, frame.ItemID, time.Now(), len(frame.Audio), written)
		frame.writtenBytes(written)
		return true
	}

	// Take sole ownership of the output channel before reading it. Controls
	// queued for the previous renderer are stale for this fresh player.
	carried := acquireAudioBridgeOutput(live)
	if a.thinker != nil && a.thinker.threads != nil {
		_, t := a.thinker.threads.findManagedThread(live.threadID())
		if t != nil && t.Realtime != nil {
			t.Realtime.discardStaleRendererControls(reg.control)
		}
	}
	for i, frame := range carried {
		if !writeFrame(frame) {
			for _, rest := range carried[i+1:] {
				carryAudioBridgeFrame(live, rest)
			}
			break
		}
	}

	for termination == nil {
		select {
		case control, ok := <-reg.control:
			if !ok {
				reg.control = nil
				continue
			}
			if err := writeControl(control); err != nil {
				termination = classifyRealtimeBridgeError("core", "write", err)
				cancel(termination)
			}
			continue
		default:
		}
		select {
		case <-providerStates:
			if err := writeControl(providerStateSource.providerStateControl()); err != nil {
				termination = classifyRealtimeBridgeError("core", "write", err)
				cancel(termination)
			}
		case <-ctx.Done():
			termination = classifyRealtimeBridgeError("context", "close", context.Cause(ctx))
		case frame, ok := <-reg.audioOut:
			if !ok {
				discardCarriedAudio(reg.audioOut)
				termination = newRealtimeBridgeEnd(
					"core", "close", ws.StatusNormalClosure,
					"audio output closed", "", true,
				)
				cancel(termination)
				break
			}
			batch := takeOrderedAudio(reg.audioOut, frame)
			for i, f := range batch {
				if !writeFrame(f) {
					for _, rest := range batch[i+1:] {
						carryAudioBridgeFrame(live, rest)
					}
					break
				}
			}
		case control, ok := <-reg.control:
			if !ok {
				reg.control = nil
				continue
			}
			if err := writeControl(control); err != nil {
				logMsg("REALTIME-AUDIO", fmt.Sprintf("control write end for thread=%s: %v", live.threadID(), err))
				termination = classifyRealtimeBridgeError("core", "write", err)
				cancel(termination)
			}
		}
	}
	// This writer no longer reads the output channel; a replacement may start.
	close(live.released)

	if termination == nil {
		termination = classifyRealtimeBridgeError("context", "close", context.Cause(ctx))
	}
	if realtimeBridgeShouldSendClose(termination) && !socket.hasSentClose() && !socket.abandoned.Load() {
		code := realtimeBridgeCloseCode(termination)
		reason := termination.data.CloseReason
		if err := socket.writeClose(code, reason); err != nil {
			logMsg("REALTIME-AUDIO", fmt.Sprintf("close write end for thread=%s: %v", live.threadID(), err))
			if termination.data.Normal {
				termination = classifyRealtimeBridgeError("core", "close", err)
			}
		} else {
			// Give a cooperative peer a short opportunity to return its Close
			// frame. This delay occurs only during shutdown, never in audio flow.
			_ = conn.SetReadDeadline(time.Now().Add(realtimeBridgeCloseHandshakeWait))
			timer := time.NewTimer(realtimeBridgeCloseHandshakeWait)
			select {
			case <-readerDone:
				if !timer.Stop() {
					select {
					case <-timer.C:
					default:
					}
				}
			case <-timer.C:
			}
		}
	}

	cancel(termination)
	_ = conn.Close()
	select {
	case <-readerDone:
	case <-time.After(time.Second):
		logMsg("REALTIME-AUDIO", fmt.Sprintf("reader did not stop promptly for thread=%s", live.threadID()))
	}

	audioBridgeMu.Lock()
	for id, connected := range audioBridgeLive {
		if connected == live {
			delete(audioBridgeLive, id)
		}
	}
	audioBridgeMu.Unlock()

	termination.data.ConnectedMS = time.Since(connectedAt).Milliseconds()
	if a.thinker != nil && a.thinker.telemetry != nil {
		a.thinker.telemetry.Emit("realtime.bridge_disconnected", live.threadID(), termination.data)
	}
	// Only the bridge that still owns the output reports a disconnect. A
	// replaced bridge must not end provider input or arm the kill timer for a
	// call that is healthy on its successor.
	if releaseAudioBridgeOutput(live) && a.thinker != nil && a.thinker.threads != nil {
		a.thinker.threads.realtimeBridgeDisconnected(live.threadID())
	}
	// Cleanup may have run while this handler was still parking frames.
	if a.thinker != nil && a.thinker.threads != nil {
		if _, t := a.thinker.threads.findManagedThread(live.threadID()); t == nil {
			discardCarriedAudio(reg.audioOut)
		}
	}
}

func runRealtimeAudioBridgeReader(
	ctx context.Context,
	socket *realtimeBridgeSocket,
	reg *audioBridgeRegistration,
	a *APIServer,
	threadID func() string,
) error {
	reader := wsutil.Reader{
		Source:         socket.conn,
		State:          ws.StateServerSide,
		CheckUTF8:      true,
		MaxFrameSize:   maxRealtimeAudioFrameBytes,
		OnIntermediate: socket.handleControl,
	}
	for {
		if err := socket.conn.SetReadDeadline(time.Now().Add(2 * time.Minute)); err != nil {
			return err
		}
		header, err := reader.NextFrame()
		if err != nil {
			return err
		}
		if header.OpCode.IsControl() {
			if err := socket.handleControl(header, &reader); err != nil {
				return err
			}
			continue
		}
		data, err := io.ReadAll(io.LimitReader(&reader, maxRealtimeAudioFrameBytes+1))
		if err != nil {
			return err
		}
		if len(data) > maxRealtimeAudioFrameBytes {
			return newRealtimeBridgeEnd(
				"client", "read", ws.StatusMessageTooBig,
				fmt.Sprintf("audio bridge frame exceeds %d bytes", maxRealtimeAudioFrameBytes),
				"protocol", false,
			)
		}
		if header.OpCode == ws.OpText {
			var control struct {
				Type        string `json:"type"`
				ItemID      string `json:"item_id"`
				AudioEndMS  int    `json:"audio_end_ms"`
				Evidence    string `json:"evidence"`
				Scope       string `json:"scope"`
				Generation  int64  `json:"session_generation"`
				CapacityMS  int    `json:"capacity_ms"`
				TimingTrace bool   `json:"timing_trace"`
			}
			if json.Unmarshal(data, &control) == nil && a.thinker != nil && a.thinker.threads != nil {
				switch control.Type {
				case "playback.ready":
					socket.window.configureTrace(control.TimingTrace)
					if socket.writeTimeout > 0 && control.CapacityMS > 0 {
						socket.window.configure(control.CapacityMS)
					}
					if control.Evidence == "" || validPlaybackEvidence(control.Evidence) {
						_, t := a.thinker.threads.findManagedThread(threadID())
						if t != nil && t.Realtime != nil {
							t.Realtime.delivery.setEvidence(control.Evidence)
						}
						a.thinker.threads.realtimePlaybackReady(threadID())
						socket.readyOnce.Do(func() { a.thinker.threads.realtimeBridgeConnected(threadID()) })
					}
				case "playback.cleared":
					if control.Scope != "" && control.Scope != "local" && control.Scope != "stream" {
						continue
					}
					socket.window.clear(control.Generation, control.ItemID)
					_, t := a.thinker.threads.findManagedThread(threadID())
					if t != nil && t.Realtime != nil {
						t.Realtime.emit("realtime.renderer_clear", map[string]any{"item_id": control.ItemID, "session_generation": control.Generation, "scope": control.Scope, "remote_playback_confirmed": false})
						if control.Generation == 0 || generationForAudioFrame(t.Realtime) == control.Generation {
							a.thinker.threads.realtimePlaybackCleared(threadID(), control.ItemID)
						}
					}
				case "playback.progress":
					if control.ItemID != "" && control.AudioEndMS >= 0 {
						if control.Evidence == "" || validPlaybackEvidence(control.Evidence) {
							_, t := a.thinker.threads.findManagedThread(threadID())
							if t != nil && t.Realtime != nil {
								socket.window.progress(control.Generation, control.ItemID, control.AudioEndMS)
								t.Realtime.acknowledgePlaybackEvidence(control.ItemID, control.AudioEndMS, control.Generation, control.Evidence)
							}
						}
					}
				case "playback.overflow":
					if control.ItemID != "" {
						// The renderer dropped this item's audio; its credit will never be
						// reported as played and must not keep the window closed.
						socket.window.clear(control.Generation, control.ItemID)
						_, t := a.thinker.threads.findManagedThread(threadID())
						if t != nil && t.Realtime != nil {
							t.Realtime.rendererPlaybackOverflowForGeneration(control.ItemID, control.Generation)
						}
					}
				case "input.speech_stopped":
					a.thinker.threads.realtimeInputSpeechStopped(threadID())
				case "input.speech_started":
					a.thinker.threads.realtimeInputSpeechStarted(threadID())
				}
			}
			continue
		}
		if header.OpCode != ws.OpBinary || len(data) == 0 {
			continue
		}
		if defaultMediaRate(socket.window.bytesPerSecond) == realtimePCMBytesPerSecond && len(data)%2 != 0 {
			return newRealtimeBridgeEnd("client", "read", ws.StatusInvalidFramePayloadData, "unaligned PCM16 audio", "protocol", false)
		}
		// Managed input goes straight to the duration-budgeted queue; never wait
		// behind provider recovery or stop reading interruption/lifecycle controls.
		if a.thinker != nil && a.thinker.threads != nil {
			_, t := a.thinker.threads.findManagedThread(threadID())
			if t != nil && t.Realtime != nil {
				t.Realtime.admitRealtimeAudio(data, time.Now())
				continue
			}
		}
		if socket.writeTimeout > 0 {
			if err := enqueueLiveRendererInput(ctx, reg.audioIn, data); err != nil {
				return err
			}
			continue
		}

		timer := time.NewTimer(100 * time.Millisecond)
		select {
		case reg.audioIn <- data:
			if !timer.Stop() {
				select {
				case <-timer.C:
				default:
				}
			}
		case <-ctx.Done():
			if !timer.Stop() {
				select {
				case <-timer.C:
				default:
				}
			}
			return context.Cause(ctx)
		case <-timer.C:
			if a.thinker != nil && a.thinker.telemetry != nil {
				a.thinker.telemetry.Emit("realtime.audio_overflow", threadID(), map[string]any{
					"direction": "input", "bytes": len(data), "reason": "thread_backpressure",
				})
			}
			return newRealtimeBridgeEnd(
				"core", "read", ws.StatusInternalServerError,
				"audio input delivery timed out", "timeout", false,
			)
		}
	}
}

func realtimePlaybackControlPayload(control string) []byte {
	if json.Valid([]byte(control)) {
		return []byte(control)
	}
	payload, _ := json.Marshal(map[string]string{"type": control})
	return payload
}
