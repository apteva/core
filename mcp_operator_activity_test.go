package core

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestActivityOnlyOnLocalSignedGateway(t *testing.T) {
	var header string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		header = r.Header.Get("X-Apteva-Tool-Activity")
		w.Write([]byte("{}"))
	}))
	defer srv.Close()
	a := operatorActivity{Span: "span", Reason: "Checking today’s météo"}
	ctx := context.WithValue(context.Background(), operatorActivityKey{}, a)
	for _, suffix := range []string{"/mcp/weather", "/mcp/weather?file_agent=1&file_auth=auth"} {
		client := &MCPHTTPServer{client: srv.Client(), url: srv.URL + suffix}
		_, _, _, err := client.doPOSTContext(ctx, []byte("{}"), false)
		if err != nil {
			t.Fatal(err)
		}
		if suffix == "/mcp/weather" {
			if header != "" {
				t.Fatal("operator text leaked")
			}
			continue
		}
		var data operatorActivity
		b, err := base64.RawURLEncoding.DecodeString(header)
		if err != nil || json.Unmarshal(b, &data) != nil || data != a {
			t.Fatal(header, err)
		}
	}
}
