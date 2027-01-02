// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package anthropicmodel_test

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/anthropicmodel"
)

// TestReplayKeepsThinkingOrder replays Claude replies that hold a thinking
// block after another block. Claude can reject a reply whose thinking was moved.
func TestReplayKeepsThinkingOrder(t *testing.T) {
	const (
		reasoning = `{"type":"thinking","thinking":"","signature":"reasoning"}`
		updateA   = `{"type":"thinking","thinking":"Checking a.","signature":"update_a"}`
		updateB   = `{"type":"thinking","thinking":"Checking b.","signature":"update_b"}`
		redacted  = `{"type":"redacted_thinking","data":"redacted"}`
		text      = `{"type":"text","text":"note"}`
		later     = `{"type":"text","text":"later"}`
		callA     = `{"type":"tool_use","id":"call_a","name":"read","input":{}}`
		callB     = `{"type":"tool_use","id":"call_b","name":"read","input":{}}`
	)
	for _, tt := range []struct {
		name string
		// replies are model turns in a row, with no user turn between them.
		replies [][]string
		want    []string
	}{
		{
			name:    "update_before_each_tool_call",
			replies: [][]string{{reasoning, updateA, callA, updateB, callB}},
			want:    []string{"reasoning", "update_a", "call_a", "update_b", "call_b"},
		},
		{
			name:    "redacted_thinking_after_text",
			replies: [][]string{{text, redacted, callA}},
			want:    []string{"note", "redacted", "call_a"},
		},
		{
			name:    "merged_into_earlier_turn",
			replies: [][]string{{reasoning, text}, {updateA, callA, updateB, callB}},
			want:    []string{"update_a", "note", "call_a", "update_b", "call_b"},
		},
		{
			name:    "merged_turn_starts_with_text",
			replies: [][]string{{reasoning, text}, {later, updateA, callA}},
			want:    []string{"note", "later", "update_a", "call_a"},
		},
		{
			name:    "later_turn_without_thinking",
			replies: [][]string{{reasoning, text, redacted}, {later}},
			want:    []string{"reasoning", "note", "redacted", "later"},
		},
		{
			name:    "later_turn_with_only_thinking",
			replies: [][]string{{text}, {reasoning, redacted}},
			want:    []string{"reasoning", "redacted", "note"},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var calls int
			var body struct {
				Messages []struct {
					Role    string
					Content []map[string]any
				}
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				content := later
				if calls < len(tt.replies) {
					content = strings.Join(tt.replies[calls], ",")
				} else if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Errorf("decode request: %v", err)
				}
				calls++
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, fmt.Sprintf(`{"id":"msg","type":"message","role":"assistant","model":"claude-sonnet-5-5","stop_reason":"end_turn","content":[%s],"usage":{"input_tokens":1,"output_tokens":1}}`, content))
			}))
			defer srv.Close()

			m, err := anthropicmodel.NewModel(t.Context(), "claude-sonnet-5-5", anthropicmodel.ClientConfig{
				APIKey:  "test-key",
				BaseURL: srv.URL,
			})
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			generate := func(contents []*genai.Content) *genai.Content {
				t.Helper()
				var got *genai.Content
				for resp, err := range m.GenerateContent(t.Context(), &model.LLMRequest{Contents: contents}, false) {
					if err != nil {
						t.Fatalf("GenerateContent() error = %v", err)
					}
					got = resp.Content
				}
				return got
			}

			history := genai.Text("go")
			for range tt.replies {
				history = append(history, generate(genai.Text("go")))
			}
			generate(append(history, genai.NewContentFromText("continue", genai.RoleUser)))

			if len(body.Messages) != 3 || body.Messages[1].Role != "assistant" {
				t.Fatalf("got %d messages, want user, assistant, user", len(body.Messages))
			}
			var got []string
			for _, block := range body.Messages[1].Content {
				for _, key := range []string{"signature", "data", "text", "id"} {
					if v, ok := block[key].(string); ok {
						got = append(got, v)
					}
				}
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("replayed blocks = %v, want %v", got, tt.want)
			}
		})
	}
}
