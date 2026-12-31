package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestNativeQwenLoggingPreservesResponseController(t *testing.T) {
	server := httptest.NewServer(withLogging(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ctl := http.NewResponseController(w)
		if err := ctl.SetWriteDeadline(time.Now().Add(3 * time.Second)); err != nil {
			t.Errorf("write deadline through logging: %v", err)
			http.Error(w, "deadline", 500)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if _, err := io.WriteString(w, "data: fixture\n\n"); err != nil {
			t.Errorf("write: %v", err)
			return
		}
		if err := ctl.Flush(); err != nil {
			t.Errorf("flush through logging: %v", err)
		}
		if err := ctl.SetWriteDeadline(time.Time{}); err != nil {
			t.Errorf("reset deadline: %v", err)
		}
	})))
	defer server.Close()
	client := server.Client()
	client.Timeout = 5 * time.Second
	resp, err := client.Get(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	got, err := io.ReadAll(resp.Body)
	if err != nil || resp.StatusCode != 200 || string(got) != "data: fixture\n\n" {
		t.Fatalf("stream status=%d data=%q error=%v", resp.StatusCode, got, err)
	}
}
