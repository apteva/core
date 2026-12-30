package core

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
)

// Bind the hold to a session and the operation, not a provider-generated
// call ID. A retry normally gets a new ID and a new explanation.
func (s *Session) uncertainPath(name string, args map[string]string) string {
	if s == nil || s.path == "" {
		return ""
	}
	input := operationArgs(args)
	data, _ := json.Marshal([]any{name, input})
	return fmt.Sprintf("%s.uncertain-%x", s.path, sha256.Sum256(data))
}
func (s *Session) flagUncertain(name string, args map[string]string, id string) error {
	path := s.uncertainPath(name, args)
	if path == "" {
		return nil
	}
	// Only the operation ID is needed to reconcile against the session log.
	return os.WriteFile(path, []byte(id), 0600)
}
func (s *Session) uncertain(name string, args map[string]string) bool {
	path := s.uncertainPath(name, args)
	if path == "" {
		return false
	}
	_, err := os.Stat(path)
	return !os.IsNotExist(err)
}

// The model explanation is stripped before dispatch but remains in the session.
func operationArgs(args map[string]string) map[string]string {
	input := map[string]string{}
	for k, v := range args {
		if k != "_reason" {
			input[k] = v
		}
	}
	return input
}
