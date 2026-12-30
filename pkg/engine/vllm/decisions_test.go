/*
Copyright 2026 The llm-d-inference-sim Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package vllm

import (
	"encoding/json"
	"strconv"
	"strings"
	"testing"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"
)

type testDecisionProtocol int

const (
	systemOne testDecisionProtocol = iota
	decisions
)

func newTestDecisionProtocol(protocol testDecisionProtocol) (endpoint.DecisionProtocol, *decisionState) {
	if protocol == systemOne {
		p := &systemOneProtocol{}
		return p, &p.decisionState
	}
	p := &decisionsProtocol{}
	return p, &p.decisionState
}

var _ = Describe("Decision API", func() {
	DescribeTable("rejects malformed JSON and field types during decoding",
		func(protocol testDecisionProtocol, body string, expectedMessage ...string) {
			p, _ := newTestDecisionProtocol(protocol)
			req := &endpoint.DecisionRequest{Protocol: p}
			err := req.Unmarshal([]byte(body))
			Expect(err).NotTo(Succeed())
			if len(expectedMessage) > 0 {
				Expect(err).To(MatchError(expectedMessage[0]))
			}
		},
		Entry("malformed JSON", systemOne, `{"state":`),
		Entry("question object required", systemOne, `{"state":"x","questions":[]}`),
		Entry("question array required", decisions, `{"model":"test","input":"x","questions":{}}`),
		Entry("unsupported choice value type", decisions, `{"model":"test","input":"x","questions":[{"type":"choice","instructions":"q","choices":[{"value":1},{"value":2}]}]}`),
		Entry("unknown question field", systemOne, `{"state":"x","questions":{"q":{"type":"noul","depends_on":["x"]}}}`),
		Entry("unknown question type", systemOne, `{"state":"x","questions":{"q":{"type":"other"}}}`),
		Entry("bad noul criteria", systemOne, `{"state":"x","questions":{"q":{"type":"noul","criteria":["yes","no"]}}}`, "noul criteria must be an object"),
		Entry("unknown noul criteria key", systemOne, `{"state":"x","questions":{"q":{"type":"noul","criteria":{"yes":"desc"}}}}`, "noul criteria keys must be 'true' or 'false'"),
		Entry("duplicate criteria", systemOne, `{"state":"x","questions":{"q":{"type":"choice","criteria":{"a":null,"a":null}}}}`),
		Entry("null name", decisions, `{"model":"test","input":"x","questions":[{"type":"predicate","instructions":"q","name":null}]}`),
		Entry("null description", decisions, `{"model":"test","input":"x","questions":[{"type":"choice","instructions":"q","choices":[{"value":"a","description":null},{"value":"b"}]}]}`),
		Entry("image input", decisions, `{"model":"test","input":[{"role":"user","content":[{"type":"input_image","image_url":"x"}]}],"questions":[{"type":"predicate","instructions":"q"}]}`),
		Entry("predicate with choices", decisions, `{"model":"test","input":"x","questions":[{"type":"predicate","instructions":"q","choices":null}]}`),
		Entry("choice with levels", decisions, `{"model":"test","input":"x","questions":[{"type":"choice","instructions":"q","levels":null}]}`),
		Entry("score with choices", decisions, `{"model":"test","input":"x","questions":[{"type":"score","instructions":"q","choices":null}]}`),
		Entry("trailing JSON", systemOne, `{"state":"x","questions":{"q":{"type":"noul"}}} {}`),
		Entry("question type casing", systemOne, `{"state":"x","questions":{"q":{"Type":"noul"}}}`),
		Entry("score label casing", decisions, `{"model":"test","input":"x","questions":[{"type":"score","instructions":"q","levels":[{"Label":"low"},{"label":"high"}]}]}`),
	)

	DescribeTable("separates semantic validation from decoding",
		func(protocol testDecisionProtocol, body, message string) {
			p, _ := newTestDecisionProtocol(protocol)
			req := &endpoint.DecisionRequest{Protocol: p, DefaultModel: common.TestModelName}
			Expect(req.Unmarshal([]byte(body))).To(Succeed())
			err := req.Validate(nil)
			Expect(err).NotTo(BeNil())
			Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
			Expect(err.Message).To(ContainSubstring(message))
		},
		Entry("required state", systemOne, `{"questions":{"q":{"type":"noul"}}}`, "state is required"),
		Entry("null state", systemOne, `{"state":null,"questions":{"q":{"type":"noul"}}}`, "state is required"),
		Entry("required model", decisions, `{"input":"x","questions":[{"type":"predicate","instructions":"q"}]}`, "model is required"),
		Entry("required input", decisions, `{"model":"test","questions":[{"type":"predicate","instructions":"q"}]}`, "input is required"),
		Entry("null input", decisions, `{"model":"test","input":null,"questions":[{"type":"predicate","instructions":"q"}]}`, "input is required"),
		Entry("empty questions", systemOne, `{"state":"x","questions":{}}`, "questions must contain"),
		Entry("empty question id", systemOne, `{"state":"x","questions":{"":{"type":"noul"}}}`, "question ids"),
		Entry("empty System One choices", systemOne, `{"state":"x","questions":{"q":{"type":"choice","criteria":{}}}}`, "choice criteria must not be empty"),
		Entry("empty Decisions choices", decisions, `{"model":"test","input":"x","questions":[{"type":"choice","instructions":"q","choices":[]}]}`, "choices must not be empty"),
		Entry("empty System One score levels", systemOne, `{"state":"x","questions":{"q":{"type":"score","criteria":[]}}}`, "score criteria must not be empty"),
		Entry("empty Decisions score levels", decisions, `{"model":"test","input":"x","questions":[{"type":"score","instructions":"q","levels":[]}]}`, "score levels must not be empty"),
		Entry("duplicate choices", decisions, `{"model":"test","input":"x","questions":[{"type":"choice","instructions":"q","choices":[{"value":true},{"value":true}]}]}`, "distinct"),
		Entry("converted score labels", systemOne, `{"state":"x","questions":{"q":{"type":"score","criteria":[true,"True"]}}}`, "distinct"),
		Entry("required instructions", decisions, `{"model":"test","input":"x","questions":[{"type":"predicate"}]}`, "instructions is required"),
		Entry("required score label", decisions, `{"model":"test","input":"x","questions":[{"type":"score","instructions":"q","levels":[{},{"label":"high"}]}]}`, "label is required"),
		Entry("null score label", decisions, `{"model":"test","input":"x","questions":[{"type":"score","instructions":"q","levels":[{"label":null},{"label":"high"}]}]}`, "label is required"),
		Entry("thinking", systemOne, `{"state":"x","chat_template_kwargs":{"enable_thinking":true},"questions":{"q":{"type":"noul"}}}`, "thinking must be off"),
		Entry("streaming", systemOne, `{"state":"x","stream":true,"questions":{"q":{"type":"noul"}}}`, "does not support streaming"),
		Entry("media", systemOne, `{"state":"x","audio":["url"],"questions":{"q":{"type":"noul"}}}`, "does not support"),
	)

	It("accepts long instructions", func() {
		text := strings.Repeat("x", 2*1024*1024)
		raw, err := json.Marshal(map[string]any{
			"model": "test", "input": "x",
			"questions": []map[string]any{
				{"type": "predicate", "instructions": text},
			},
		})
		Expect(err).NotTo(HaveOccurred())
		p := &decisionsProtocol{}
		req := &endpoint.DecisionRequest{Protocol: p}
		Expect(req.Unmarshal(raw)).To(Succeed())
		Expect(req.Validate(nil)).To(BeNil())
		Expect(p.questions[0].instructions).To(Equal(&text))
	})

	DescribeTable("uses shared cache salt semantics",
		func(salt string) {
			for _, protocol := range []testDecisionProtocol{systemOne, decisions} {
				body := map[string]any{
					"model": "test", "cache_salt": salt, "input": "x",
					"questions": json.RawMessage(`[{"type":"predicate","instructions":"q"}]`),
				}
				if protocol == systemOne {
					delete(body, "input")
					body["state"] = "x"
					body["questions"] = json.RawMessage(`{"q":{"type":"noul"}}`)
				}
				raw, err := json.Marshal(body)
				Expect(err).NotTo(HaveOccurred())
				p, _ := newTestDecisionProtocol(protocol)
				req := &endpoint.DecisionRequest{Protocol: p}
				Expect(req.Unmarshal(raw)).To(Succeed())
				Expect(req.Validate(nil)).To(BeNil())
				if salt == "" {
					Expect(req.GetCacheSalt()).To(BeNil())
				} else {
					Expect(req.GetCacheSalt()).To(Equal(&salt))
				}
				Expect(req.Split()[0].GetCacheSalt()).To(Equal(req.GetCacheSalt()))
			}
		},
		Entry("empty", ""),
		Entry("long with special characters", strings.Repeat("tenant/a@b\\c\x00", 32)),
	)

	DescribeTable("validates normalized question count bounds",
		func(protocol testDecisionProtocol, maximum int) {
			body := `{"model":"test","input":"x","questions":[{"type":"predicate","instructions":"q"}]}`
			if protocol == systemOne {
				body = `{"state":"x","questions":{"q":{"type":"noul"}}}`
			}
			for _, size := range []int{0, 1, maximum, maximum + 1} {
				p, state := newTestDecisionProtocol(protocol)
				req := &endpoint.DecisionRequest{Protocol: p}
				Expect(req.Unmarshal([]byte(body))).To(Succeed())
				q := state.questions[0]
				state.questions = make([]decisionQuestion, size)
				for i := range size {
					q.id = strconv.Itoa(i)
					state.questions[i] = q
				}
				apiErr := req.Validate(nil)
				if size > 0 && size <= maximum {
					Expect(apiErr).To(BeNil())
				} else {
					Expect(apiErr).NotTo(BeNil())
					Expect(apiErr.Code).To(Equal(fasthttp.StatusBadRequest))
				}
			}
		},
		Entry("System One questions", systemOne, 64),
		Entry("Decisions questions", decisions, 200),
	)

	DescribeTable("accepts large option lists",
		func(protocol testDecisionProtocol, kind string) {
			const size = 300
			body := `{"model":"test","input":"x","questions":[]}`
			if protocol == systemOne {
				body = `{"state":"x","questions":{}}`
			}
			instructions := "q"
			p, state := newTestDecisionProtocol(protocol)
			req := &endpoint.DecisionRequest{Protocol: p}
			Expect(req.Unmarshal([]byte(body))).To(Succeed())
			q := decisionQuestion{id: "q", kind: kind, instructions: &instructions, values: make([]any, size)}
			for i := range size {
				q.values[i] = strconv.Itoa(i)
				if kind == "score" {
					q.legend = append(q.legend, json.RawMessage(strconv.Quote(strconv.Itoa(i))))
					if protocol == decisions {
						q.values[i] = i
					}
				}
			}
			state.questions = []decisionQuestion{q}
			Expect(req.Validate(nil)).To(BeNil())
			if protocol == systemOne {
				answers, _ := p.(*systemOneProtocol).SystemOneAnswers()
				Expect(answers[0].Probabilities).To(HaveLen(size))
			} else {
				Expect(p.(*decisionsProtocol).DecisionAnswers()[0].Probabilities).To(HaveLen(size))
			}
		},
		Entry("System One choices", systemOne, "choice"),
		Entry("System One levels", systemOne, "score"),
		Entry("Decisions choices", decisions, "choice"),
		Entry("Decisions levels", decisions, "score"),
	)

	DescribeTable("converts nested score levels without per-level copies",
		func(prefix, suffix, expectedPrefix string) {
			const depth = 1024
			text := strings.Repeat("x", 64*1024)
			level := strings.Repeat(prefix, depth) + strconv.Quote(text) + strings.Repeat(suffix, depth)
			body := []byte(`{"state":"x","questions":{"q":{"type":"score","criteria":[` + level + `,"high"]}}}`)
			var p *systemOneProtocol
			var req *endpoint.DecisionRequest
			result := testing.Benchmark(func(b *testing.B) {
				for range b.N {
					p = &systemOneProtocol{}
					req = &endpoint.DecisionRequest{Protocol: p}
					if err := req.Unmarshal(body); err != nil {
						b.Fatal(err)
					}
				}
			})
			// Allow decoder overhead, but not a full string copy at each nesting level.
			Expect(result.AllocedBytesPerOp()).To(BeNumerically("<", 128*len(body)))
			Expect(req.Validate(nil)).To(BeNil())
			var label string
			Expect(json.Unmarshal(p.questions[0].legend[0], &label)).To(Succeed())
			Expect(label).To(Equal(strings.Repeat(expectedPrefix, depth) + "'" + text + "'" + strings.Repeat(suffix, depth)))
		},
		Entry("arrays", "[", "]", "["),
		Entry("objects", `{"x":`, "}", "{'x': "),
	)

	DescribeTable("shares input without expanding prompts or client request IDs",
		func(protocol testDecisionProtocol, body string) {
			p, state := newTestDecisionProtocol(protocol)
			req := &endpoint.DecisionRequest{Protocol: p}
			Expect(req.Unmarshal([]byte(body))).To(Succeed())
			state.input = strings.Repeat("x", 3*1024*1024)
			req.SetRequestID(state.input)
			Expect(req.Validate(nil)).To(BeNil())
			parts := req.Split()
			Expect(parts).To(HaveLen(2))
			for _, part := range parts {
				sub := part.(*endpoint.DecisionRequest)
				Expect(sub.Prompt.Text).To(BeEmpty())
				Expect(sub.Protocol).To(BeIdenticalTo(req.Protocol))

				Expect(sub.GetRequestID()).To(HaveLen(38))
			}
			Expect(parts[0].GetRequestID()).NotTo(Equal(parts[1].GetRequestID()))
			Expect(req.GetRequestID()).To(Equal(state.input))
		},
		Entry("System One", systemOne, `{"state":"x","questions":{"q":{"type":"noul"},"r":{"type":"noul"}}}`),
		Entry("Decisions", decisions, `{"model":"test","input":"x","questions":[{"type":"predicate","instructions":"q"},{"type":"predicate","instructions":"r"}]}`),
	)

	// Answer vectors from vLLM 429a3da6654facfa792995bbbc75ee64cf83be56:
	// tests/entrypoints/generate/structured_decisions/test_{question_types,decisions}.py.
	// These are supplied probabilities, not model outputs or simulator defaults.
	DescribeTable("builds protocol answers from supplied probabilities",
		func(protocol testDecisionProtocol, question string, probabilities []float64, labelMass float64, expected string) {
			body := `{"model":"test","input":"x","questions":[` + question + `]}`
			if protocol == systemOne {
				body = `{"state":"x","questions":{"q":` + question + `}}`
			}
			p, state := newTestDecisionProtocol(protocol)
			req := &endpoint.DecisionRequest{Protocol: p}
			Expect(req.Unmarshal([]byte(body))).To(Succeed())
			Expect(req.Validate(nil)).To(BeNil())
			Expect(state.questions).To(HaveLen(1))
			var answer any
			if protocol == systemOne {
				answer = systemOneAnswer(state.questions[0], probabilities, labelMass)
			} else {
				answer = decisionAnswer(state.questions[0], probabilities, labelMass)
			}
			raw, err := json.Marshal(answer)
			Expect(err).NotTo(HaveOccurred())
			var got, want map[string]any
			Expect(json.Unmarshal(raw, &got)).To(Succeed())
			Expect(json.Unmarshal([]byte(expected), &want)).To(Succeed())
			for _, field := range []string{"confidence", "score", "noul", "probability"} {
				if value, ok := want[field]; ok {
					Expect(got).To(HaveKey(field))
					Expect(got[field]).To(BeNumerically("~", value, 1e-12), field)
					delete(got, field)
					delete(want, field)
				}
			}
			// Probability entries are copied unchanged; compare their types and order exactly.
			Expect(got).To(Equal(want))
		},
		Entry("System One choice selects a non-first maximum", systemOne,
			`{"type":"choice","instructions":"Which team?","criteria":{"billing":"money","outage":null,"other":null}}`,
			[]float64{0.2, 0.7, 0.1}, 0.5,
			`{"type":"choice","choice":"outage","probabilities":{"billing":0.2,"outage":0.7,"other":0.1},"confidence":0.35}`),
		Entry("System One singleton confidence uses label mass", systemOne,
			`{"type":"choice","criteria":{"only":null}}`, []float64{1}, 0.4,
			`{"type":"choice","choice":"only","probabilities":{"only":1},"confidence":0.4}`),
		Entry("System One noul returns the yes probability", systemOne,
			`{"type":"noul","instructions":"Reply within the hour?"}`, []float64{0.8, 0.2}, 0.5,
			`{"type":"noul","noul":0.8,"probabilities":{"yes":0.8,"no":0.2},"confidence":0.4}`),
		Entry("System One score uses zero-based indices and a legend", systemOne,
			`{"type":"score","instructions":"How angry?","criteria":["calm","annoyed","furious"]}`,
			[]float64{0.5, 0.25, 0.25}, 0.4,
			`{"type":"score","score":0.75,"legend":{"0":"calm","1":"annoyed","2":"furious"},"probabilities":{"0":0.5,"1":0.25,"2":0.25},"confidence":0.2}`),
		Entry("Decisions predicate has null name and no confidence", decisions,
			`{"type":"predicate","instructions":"Is it damaged?"}`, []float64{0.1, 0.9}, 0.5,
			`{"type":"predicate","name":null,"probability":0.9}`),
		Entry("Decisions choice preserves boolean and string values", decisions,
			`{"type":"choice","name":"decision","instructions":"Select a value.","choices":[{"value":true},{"value":"true"},{"value":false}]}`,
			[]float64{0.7, 0.2, 0.1}, 0.5,
			`{"type":"choice","name":"decision","choice":true,"probabilities":[{"value":true,"probability":0.7},{"value":"true","probability":0.2},{"value":false,"probability":0.1}],"confidence":0.35}`),
		Entry("Decisions score uses weighted indices and maximum confidence", decisions,
			`{"type":"score","instructions":"Rate severity.","levels":[{"label":"low"},{"label":"medium"},{"label":"high"}]}`,
			[]float64{0.1, 0.7, 0.2}, 0.8,
			`{"type":"score","name":null,"score":1.1,"probabilities":[{"value":0,"label":"low","probability":0.1},{"value":1,"label":"medium","probability":0.7},{"value":2,"label":"high","probability":0.2}],"confidence":0.56}`),
		Entry("Decisions repeated score labels retain distinct positions", decisions,
			`{"type":"score","instructions":"Rate severity.","levels":[{"label":"damage","description":"cosmetic"},{"label":"damage","description":"unusable"}]}`,
			[]float64{0.1, 0.9}, 0.8,
			`{"type":"score","name":null,"score":0.9,"probabilities":[{"value":0,"label":"damage","probability":0.1},{"value":1,"label":"damage","probability":0.9}],"confidence":0.72}`),
		// Additional regressions for criteria, zero values, and argmax ties.
		Entry("System One noul accepts empty criteria", systemOne,
			`{"type":"noul","criteria":{}}`, []float64{0.8, 0.2}, 0.5,
			`{"type":"noul","noul":0.8,"probabilities":{"yes":0.8,"no":0.2},"confidence":0.4}`),
		Entry("System One noul accepts true criteria alone", systemOne,
			`{"type":"noul","criteria":{"true":"desc"}}`, []float64{0.8, 0.2}, 0.5,
			`{"type":"noul","noul":0.8,"probabilities":{"yes":0.8,"no":0.2},"confidence":0.4}`),
		Entry("System One noul accepts false criteria alone", systemOne,
			`{"type":"noul","criteria":{"false":"desc"}}`, []float64{0.8, 0.2}, 0.5,
			`{"type":"noul","noul":0.8,"probabilities":{"yes":0.8,"no":0.2},"confidence":0.4}`),
		Entry("System One singleton score is zero", systemOne,
			`{"type":"score","criteria":["only"]}`, []float64{1}, 1.0,
			`{"type":"score","score":0,"legend":{"0":"only"},"probabilities":{"0":1},"confidence":1}`),
		Entry("Decisions singleton choice has probability one", decisions,
			`{"type":"choice","instructions":"q","choices":[{"value":"only"}]}`, []float64{1}, 1.0,
			`{"type":"choice","name":null,"choice":"only","probabilities":[{"value":"only","probability":1}],"confidence":1}`),
		Entry("Decisions singleton score is zero", decisions,
			`{"type":"score","instructions":"q","levels":[{"label":"only"}]}`, []float64{1}, 1.0,
			`{"type":"score","name":null,"score":0,"probabilities":[{"value":0,"label":"only","probability":1}],"confidence":1}`),
		Entry("System One noul confidence can exceed the yes probability", systemOne,
			`{"type":"noul"}`, []float64{0, 1}, 0.5,
			`{"type":"noul","noul":0,"probabilities":{"yes":0,"no":1},"confidence":0.5}`),
		Entry("System One tied choices retain caller order", systemOne,
			`{"type":"choice","criteria":{"zebra":null,"apple":null}}`, []float64{0.5, 0.5}, 0.4,
			`{"type":"choice","choice":"zebra","probabilities":{"zebra":0.5,"apple":0.5},"confidence":0.2}`),
		Entry("System One score retains a zero result", systemOne,
			`{"type":"score","criteria":["low","high"]}`, []float64{1, 0}, 0.5,
			`{"type":"score","score":0,"legend":{"0":"low","1":"high"},"probabilities":{"0":1,"1":0},"confidence":0.5}`),
		Entry("Decisions selects a non-first boolean false with zero confidence", decisions,
			`{"type":"choice","instructions":"q","choices":[{"value":"false"},{"value":false}]}`, []float64{0.1, 0.9}, 0.0,
			`{"type":"choice","name":null,"choice":false,"probabilities":[{"value":"false","probability":0.1},{"value":false,"probability":0.9}],"confidence":0}`),
		Entry("Decisions tied choices preserve an empty string and name", decisions,
			`{"type":"choice","name":"","instructions":"q","choices":[{"value":""},{"value":false}]}`, []float64{0.5, 0.5}, 0.4,
			`{"type":"choice","name":"","choice":"","probabilities":[{"value":"","probability":0.5},{"value":false,"probability":0.5}],"confidence":0.2}`),
		Entry("Decisions predicate retains zero probability", decisions,
			`{"type":"predicate","instructions":"q"}`, []float64{1, 0}, 0.5,
			`{"type":"predicate","name":null,"probability":0}`),
		Entry("Decisions score retains a zero result", decisions,
			`{"type":"score","instructions":"q","levels":[{"label":"low"},{"label":"high"}]}`, []float64{1, 0}, 0.5,
			`{"type":"score","name":null,"score":0,"probabilities":[{"value":0,"label":"low","probability":1},{"value":1,"label":"high","probability":0}],"confidence":0.5}`),
		Entry("System One score legends use Python strings", systemOne,
			`{"type":"score","criteria":[null,true,1.0,{"z":"discarded","a":[true,false,"low"],"z":null}]}`, []float64{0.5, 0.25, 0.125, 0.125}, 1.0,
			`{"type":"score","score":0.875,"legend":{"0":"None","1":"True","2":"1.0","3":"{'z': None, 'a': [True, False, 'low']}"},"probabilities":{"0":0.5,"1":0.25,"2":0.125,"3":0.125},"confidence":0.5}`),
	)
	It("marshals System One score legend bytes verbatim for quotes and angle brackets", func() {
		p := &systemOneProtocol{}
		req := &endpoint.DecisionRequest{Protocol: p}
		body := []byte(`{"state":"x","questions":{"q":{"type":"score","criteria":["say \"hi\" <all>",{"k":"a\"b<c"}]}}}`)
		Expect(req.Unmarshal(body)).To(Succeed())
		Expect(req.Validate(nil)).To(BeNil())
		answer := systemOneAnswer(p.questions[0], []float64{0.6, 0.4}, 1.0)
		raw, err := json.Marshal(answer)
		Expect(err).NotTo(HaveOccurred())
		var wire struct {
			Legend json.RawMessage `json:"legend"`
		}
		Expect(json.Unmarshal(raw, &wire)).To(Succeed())
		Expect(string(wire.Legend)).To(Equal(`{"0":"say \"hi\" \u003call\u003e","1":"{'k': 'a\"b\u003cc'}"}`))
	})

	DescribeTable("renders each parsed question with the shared input",
		func(protocol testDecisionProtocol, body string) {
			p, state := newTestDecisionProtocol(protocol)
			req := &endpoint.DecisionRequest{Protocol: p}
			Expect(req.Unmarshal([]byte(body))).To(Succeed())
			Expect(req.Validate(nil)).To(BeNil())
			Expect(req.Split()).To(HaveLen(len(state.questions)))
			for i, q := range state.questions {
				Expect(req.Protocol.PromptText(i)).To(Equal(state.input + "\n" + q.prompt))
			}
		},
		Entry("vLLM System One", systemOne, `{"state":"x","State":0,"Priority":null,"questions":{"z":{"type":"noul"},"a":{"type":"noul"}}}`),
		Entry("vLLM Decisions", decisions, `{"model":"test","input":"x","questions":[{"type":"predicate","instructions":"q"}]}`),
		Entry("text messages", decisions, `{"model":"test","input":[{"role":"user","content":"hello"},{"role":"user","content":[{"type":"input_text","text":"hi"},{"type":"input_text","text":"there"}]}],"questions":[{"type":"predicate","instructions":"q"}]}`),
		Entry("empty score label", decisions, `{"model":"test","input":"x","questions":[{"type":"score","instructions":"q","levels":[{"label":""},{"label":"high"}]}]}`),
	)
})
