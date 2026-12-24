/*
Copyright 2025 The llm-d-inference-sim Authors.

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

package dataset

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	. "github.com/onsi/ginkgo/v2"
	"k8s.io/klog/v2"

	. "github.com/onsi/gomega"

	_ "github.com/ncruces/go-sqlite3/driver"
)

const (
	tokenizerTmpDir = "./test_tokenizers"
	validDBPath     = ".llm-d/test.valid.sqlite3"
)

type validDBElement struct {
	input          string
	messages       []api.Message
	tokenizedInput api.Tokenized
	hexa           string
	respTokens     api.Tokenized
}

var _ = Describe("CustomDataset", Ordered, func() {
	var (
		sqliteHelper          *sqliteHelper
		dsDownloader          *customDatasetDownloader
		file_folder           string
		path                  string
		tableName             string
		pathToInvalidDB       string
		pathNotExist          string
		pathToInvalidTableDB  string
		pathToInvalidColumnDB string
		pathToInvalidTypeDB   string
		random                *common.Random
		validDB               []validDBElement
	)

	BeforeAll(func() {
		random = common.NewRandom(time.Now().UnixNano(), 8080)
		file_folder = ".llm-d"
		path = file_folder + "/test.sqlite3"
		err := os.MkdirAll(file_folder, os.ModePerm)
		Expect(err).NotTo(HaveOccurred())
		tableName = "llmd"
		pathNotExist = file_folder + "/test.notexist.sqlite3"
		pathToInvalidDB = file_folder + "/test.invalid.sqlite3"
		pathToInvalidTableDB = file_folder + "/test.invalid.table.sqlite3"
		pathToInvalidColumnDB = file_folder + "/test.invalid.column.sqlite3"
		pathToInvalidTypeDB = file_folder + "/test.invalid.type.sqlite3"

		validDB = make([]validDBElement, 3)

		// #1 in db: input1, completions, short response
		validDB[0].input = "1, 2, 3, 4, 5, 6, 7, 8, 9, 10"
		validDB[0].hexa = "73205d2e432e6b117e0b75cdddeac019ee863f4b524f75bf57c15c5a47a445e4"
		validDB[0].respTokens = api.Tokenized{
			Strings: []string{"Hello", " human", "!"},
			Tokens:  []uint32{9707, 3738, 0},
		}

		// #3 in db: input2, message1, completions, long response
		validDB[1].input = "Hello world!"
		validDB[1].hexa = "90db35b48bf168f20fa36537861e1d64fac6af372267aec9d10437a3f83f8bec"
		validDB[1].respTokens = api.Tokenized{
			Strings: []string{"this", " is", " assistant", " long", " response", ",", " it", " should", " contain", " at",
				" least", " ", "1", "0", " tokens"},
			Tokens: []uint32{574, 374, 17847, 1293, 2033, 11, 432, 1265, 6644, 518, 3245, 220, 16, 15, 11211},
		}

		// #6 in db: input2, message2, chat completions, short response
		validDB[2].input = ""
		validDB[2].messages = []api.Message{
			{Role: api.RoleUser, Content: api.ChatComplContent{Raw: "Hello world!"}},
			{Role: api.RoleAssistant, Content: api.ChatComplContent{Raw: "this is assistant long response, it should contain at least 10 tokens"}},
			{Role: api.RoleUser, Content: api.ChatComplContent{Raw: "Hello world again"}},
		}
		validDB[2].hexa = "a57863ca4a26f377c8e67471c418ab26315b6d60b323ce34676de0aca3f7cec8"
		validDB[2].respTokens = api.Tokenized{
			Strings: []string{"short", " response"},
			Tokens:  []uint32{8676, 2033},
		}

		for i := range validDB {
			var tokens []uint32
			var strTokens []string
			var err error

			if len(validDB[i].input) > 0 {
				// has prompt
				tokens, strTokens, err = tokenizerMngr.RealTokenizer().RenderText(validDB[i].input)
			} else {
				// has messages
				tokens, strTokens, _, err = tokenizerMngr.RealTokenizer().RenderMessages(validDB[i].messages, api.RenderTools{}, "")
			}
			Expect(err).ToNot(HaveOccurred())
			Expect(tokens).ToNot(BeNil())
			Expect(tokens).ToNot(BeEmpty())
			if len(validDB[i].input) > 0 {
				// for text rendering string tokens returned, for chat string tokens array is empty
				Expect(strTokens).ToNot(BeNil())
				Expect(strTokens).ToNot(BeEmpty())
			}
			validDB[i].tokenizedInput = api.Tokenized{Tokens: tokens, Strings: strTokens}
		}
	})

	BeforeEach(func() {
		sqliteHelper = newSqliteHelper("llmd", false, klog.Background())
		dsDownloader = newDsDownloader(klog.Background())
	})

	AfterAll(func() {
		// remove temp test db if exists
		err := os.Remove(path)
		Expect(err).To(Or(BeNil(), MatchError(os.ErrNotExist)))
		// remove test tokenizer directory
		err = os.RemoveAll(tokenizerTmpDir)
		Expect(err).NotTo(HaveOccurred())
	})

	It("should return error for invalid DB path", func() {
		err := sqliteHelper.connectToDB("/invalid/path/to/db.sqlite", false)
		Expect(err).To(HaveOccurred())
	})

	It("should download file from url", func() {
		// remove file if it exists
		_, err := os.Stat(path)
		if err == nil {
			err = os.Remove(path)
			Expect(err).NotTo(HaveOccurred())
		}
		url := "https://llm-d.ai"
		err = dsDownloader.downloadDataset(context.Background(), url, path)
		Expect(err).NotTo(HaveOccurred())
		_, err = os.Stat(path)
		Expect(err).NotTo(HaveOccurred())
		err = os.Remove(path)
		Expect(err).NotTo(HaveOccurred())
	})

	It("should not download file from url", func() {
		url := "https://256.256.256.256" // invalid url
		err := dsDownloader.downloadDataset(context.Background(), url, path)
		Expect(err).To(HaveOccurred())
	})

	It("should successfully init dataset", func() {
		dataset := &CustomDataset{}
		err := dataset.Init(context.Background(), klog.Background(), random, validDBPath, tableName, false, false, 1024, tokenizerMngr.RealTokenizer())
		Expect(err).NotTo(HaveOccurred())

		row := dataset.sqliteHelper.db.QueryRow(fmt.Sprintf("SELECT n_gen_tokens FROM llmd WHERE prompt_hash=X'%s';", validDB[0].hexa))
		var n_gen_tokens int
		err = row.Scan(&n_gen_tokens)
		Expect(err).NotTo(HaveOccurred())
		Expect(n_gen_tokens).To(Equal(validDB[0].respTokens.Length()))

		var jsonStr string
		row = dataset.sqliteHelper.db.QueryRow(fmt.Sprintf("SELECT gen_tokens FROM llmd WHERE prompt_hash=X'%s';", validDB[0].hexa))
		err = row.Scan(&jsonStr)
		Expect(err).NotTo(HaveOccurred())
		var tokenized api.Tokenized
		err = json.Unmarshal([]byte(jsonStr), &tokenized)
		Expect(err).NotTo(HaveOccurred())
		Expect(tokenized).To(Equal(validDB[0].respTokens))

		err = dataset.sqliteHelper.db.Close()
		Expect(err).NotTo(HaveOccurred())
	})

	It("should return error for non-existing DB path", func() {
		err := sqliteHelper.connectToDB(pathNotExist, false)
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("database file does not exist"))
	})

	It("should return error for invalid DB file", func() {
		err := sqliteHelper.connectToDB(pathToInvalidDB, false)
		Expect(err).To(HaveOccurred())
	})

	It("should return error for DB with invalid table", func() {
		err := sqliteHelper.connectToDB(pathToInvalidTableDB, false)
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("failed to verify database"))
	})

	It("should return error for DB with invalid column", func() {
		err := sqliteHelper.connectToDB(pathToInvalidColumnDB, false)
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("missing expected column"))
	})

	It("should return error for DB with invalid column type", func() {
		err := sqliteHelper.connectToDB(pathToInvalidTypeDB, false)
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("has incorrect type"))
	})

	It("should return correct prompt hash in bytes", func() {
		req := &api.TextCompletionsRequest{}
		req.SetTokenizedPrompt(&validDB[0].tokenizedInput)
		dataset := &CustomDataset{}
		hashBytes := dataset.getPromptHash(req)
		hashHex := dataset.getPromptHashHex(hashBytes)
		Expect(hashHex).To(Equal(validDB[0].hexa))
	})

	It("should return correct prompt hash in hex", func() {
		tokens, strTokens, err := tokenizerMngr.RealTokenizer().RenderText(validDB[0].input)
		Expect(err).NotTo(HaveOccurred())
		Expect(tokens).To(Equal(validDB[0].tokenizedInput.Tokens))
		Expect(strTokens).To(Equal(validDB[0].tokenizedInput.Strings))

		prompt := api.Tokenized{Tokens: tokens, Strings: strTokens}
		Expect(prompt).To(Equal(validDB[0].tokenizedInput))

		req := &api.TextCompletionsRequest{}
		req.SetTokenizedPrompt(&prompt)
		dataset := &CustomDataset{}
		hashBytes := dataset.getPromptHash(req)
		hashHex := dataset.getPromptHashHex(hashBytes)
		Expect(hashHex).To(Equal(validDB[0].hexa))
	})

	Context("custom dataset", func() {
		dataset := &CustomDataset{}
		maxTokens := int64(20)
		smallMaxTokens := int64(2)
		exactMaxToken := int64(4)

		BeforeAll(func() {
			err := dataset.Init(context.Background(), klog.Background(), random, validDBPath, tableName, false, false, 1024, tokenizerMngr.RealTokenizer())
			Expect(err).NotTo(HaveOccurred())
		})

		AfterAll(func() {
			err := dataset.sqliteHelper.db.Close()
			Expect(err).NotTo(HaveOccurred())
		})

		DescribeTable("should work correctly in random mode with ignore eos",
			func(index int, maxTokens *int64, isChat bool, expectedFinishReason string) {
				var req api.Request
				if isChat {
					chatReq := api.ChatCompletionsRequest{MaxTokens: maxTokens}
					chatReq.IgnoreEOS = true
					req = &chatReq
				} else {
					textReq := api.TextCompletionsRequest{}
					textReq.MaxTokens = maxTokens
					textReq.IgnoreEOS = true
					req = &textReq
				}
				req.SetTokenizedPrompt(&validDB[index].tokenizedInput)
				tokens, finishReason, err := dataset.GetResponseTokens(req)
				Expect(err).NotTo(HaveOccurred())
				Expect(finishReason).To(Equal(expectedFinishReason))
				if maxTokens != nil {
					Expect(tokens.Strings).To(HaveLen(int(*maxTokens)))
				}
			},
			func(index int, maxTokens *int64, isChat bool, expectedFinishReason string) string {
				return fmt.Sprintf("validDB index: '%d', maxTokens: %s, isChat: %t, expectedFinishReason: %s", index, maxTokensToStr(maxTokens), isChat, expectedFinishReason)
			},
			Entry(nil, 1, &maxTokens, false, common.LengthFinishReason),
			Entry(nil, 1, &maxTokens, true, common.LengthFinishReason),
			Entry(nil, 1, &smallMaxTokens, false, common.LengthFinishReason),
			Entry(nil, 1, &smallMaxTokens, true, common.LengthFinishReason),
			Entry(nil, 1, &exactMaxToken, true, common.LengthFinishReason),
			Entry(nil, 0, &maxTokens, false, common.LengthFinishReason),
			Entry(nil, 0, &maxTokens, true, common.LengthFinishReason),
			Entry(nil, 0, &smallMaxTokens, false, common.LengthFinishReason),
			Entry(nil, 0, &smallMaxTokens, true, common.LengthFinishReason),
			Entry(nil, 0, &exactMaxToken, false, common.LengthFinishReason),
			Entry(nil, 0, &exactMaxToken, true, common.LengthFinishReason),
		)

		It("should return tokens for existing prompt", func() {
			req := &api.TextCompletionsRequest{}
			req.SetTokenizedPrompt(&validDB[1].tokenizedInput)

			tokens, finishReason, err := dataset.GetResponseTokens(req)
			Expect(err).NotTo(HaveOccurred())
			Expect(finishReason).To(Equal(common.StopFinishReason))
			Expect(*tokens).To(Equal(validDB[1].respTokens))
		})

		It("should return at most 2 tokens for existing prompt", func() {
			req := &api.TextCompletionsRequest{}
			req.MaxTokens = &smallMaxTokens
			req.SetTokenizedPrompt(&validDB[1].tokenizedInput)
			tokens, _, err := dataset.GetResponseTokens(req)
			Expect(err).NotTo(HaveOccurred())
			Expect(tokens.Length()).To(BeNumerically("<=", smallMaxTokens))
		})

		It("should pad a matching chat response to min_tokens", func() {
			minTokens := int64(6)
			req := api.ChatCompletionsRequest{
				MaxTokens: &maxTokens,
				MinTokens: &minTokens,
			}
			req.SetTokenizedPrompt(&validDB[0].tokenizedInput)

			Expect(dataset.getPromptHashHex(dataset.getPromptHash(&req))).To(Equal(validDB[0].hexa))

			tokens, finishReason, err := dataset.GetResponseTokens(&req)

			Expect(err).NotTo(HaveOccurred())
			Expect(tokens.Length()).To(Equal(int(minTokens)))
			Expect(tokens.Tokens).To(HaveLen(int(minTokens)))
			respLen := validDB[0].respTokens.Length()
			Expect(tokens.Strings[:respLen]).To(Equal(validDB[0].respTokens.Strings))
			Expect(IsValidText(strings.Join(tokens.Strings[respLen:], ""))).To(BeTrue())
			Expect(finishReason).To(Equal(common.StopFinishReason))
		})

		It("should pad a fallback chat response to min_tokens without exceeding the maximum", func() {
			minTokens := int64(4)
			fallbackMaxTokens := int64(5)
			req := api.ChatCompletionsRequest{
				MaxTokens: &fallbackMaxTokens,
				MinTokens: &minTokens,
				Messages: []api.Message{
					{Role: api.RoleUser, Content: api.ChatComplContent{Raw: "unmatched prompt for fallback"}},
				},
			}
			req.SetTokenizedPrompt(&api.Tokenized{
				Tokens:  []uint32{1, 2, 3, 4, 5},
				Strings: []string{"a", "b", "c", "d", "e"},
			})

			tokens, finishReason, err := dataset.GetResponseTokens(&req)

			Expect(err).NotTo(HaveOccurred())
			Expect(tokens.Length()).To(Equal(int(minTokens)))
			Expect(tokens.Length()).To(BeNumerically("<=", int(fallbackMaxTokens)))
			Expect(finishReason).To(Equal(common.StopFinishReason))
		})

		It("should successfully init dataset with in-memory option", func() {
			req := &api.TextCompletionsRequest{
				Prompt: api.PromptInput{Text: validDB[1].input},
			}
			req.SetTokenizedPrompt(&validDB[1].tokenizedInput)

			tokens, finishReason, err := dataset.GetResponseTokens(req)
			Expect(err).NotTo(HaveOccurred())
			Expect(finishReason).To(Equal(common.StopFinishReason))
			Expect(*tokens).To(Equal(validDB[1].respTokens))
		})

		It("should work correctly for chat request with multiple messages", func() {
			req := api.ChatCompletionsRequest{MaxTokens: &maxTokens}
			req.Messages = validDB[2].messages
			req.SetTokenizedPrompt(&validDB[2].tokenizedInput)

			tokens, finishReason, err := dataset.GetResponseTokens(&req)
			Expect(err).NotTo(HaveOccurred())
			Expect(tokens.Length()).To(BeNumerically("<=", maxTokens))
			Expect((tokens.Length() == int(maxTokens) && finishReason == common.LengthFinishReason) ||
				(tokens.Length() < int(maxTokens) && finishReason == common.StopFinishReason)).To(BeTrue())
		})
	})
})

var _ = Describe("custom dataset for multiple simulators", Ordered, func() {
	It("should not fail on custom datasets initialization", func() {
		tableName := "llmd"

		random1 := common.NewRandom(time.Now().UnixNano(), 8081)
		dataset1 := &CustomDataset{}
		err := dataset1.Init(context.Background(), klog.Background(), random1, validDBPath, tableName, false, false, 1024, tokenizerMngr.TestTokenizer())
		Expect(err).NotTo(HaveOccurred())

		random2 := common.NewRandom(time.Now().UnixNano(), 8082)
		dataset2 := &CustomDataset{}
		err = dataset2.Init(context.Background(), klog.Background(), random2, validDBPath, tableName, false, false, 1024, tokenizerMngr.TestTokenizer())
		Expect(err).NotTo(HaveOccurred())
	})
})

var _ = Describe("in-memory database", func() {
	var helper *sqliteHelper

	BeforeEach(func() {
		helper = newSqliteHelper("llmd", false, klog.Background())
		Expect(helper.connectToDB(validDBPath, true)).To(Succeed())
	})

	AfterEach(func() {
		helper.closeDB()
	})

	It("should serve queries on every pooled connection", func() {
		// holding one connection forces the next query onto another one
		conn, err := helper.db.Conn(context.Background())
		Expect(err).NotTo(HaveOccurred())
		defer conn.Close() //nolint:errcheck

		responses, err := helper.getRandomResponse(common.NewRandom(1, 8080))
		Expect(err).NotTo(HaveOccurred())
		Expect(responses).To(HaveLen(1))
	})

	It("should keep the data after the pool closes idle connections", func() {
		helper.db.SetMaxIdleConns(0)

		for range 2 {
			responses, err := helper.getRandomResponse(common.NewRandom(1, 8080))
			Expect(err).NotTo(HaveOccurred())
			Expect(responses).To(HaveLen(1))
		}
	})

	It("should keep the indexes of the source database", func() {
		indexedDBPath := filepath.Join(GinkgoT().TempDir(), "indexed.sqlite3")
		data, err := os.ReadFile(validDBPath)
		Expect(err).NotTo(HaveOccurred())
		Expect(os.WriteFile(indexedDBPath, data, 0o600)).To(Succeed())
		source, err := sql.Open("sqlite3", indexedDBPath)
		Expect(err).NotTo(HaveOccurred())
		_, err = source.Exec("CREATE INDEX idx_llmd_n_gen_tokens ON llmd (n_gen_tokens)")
		Expect(err).NotTo(HaveOccurred())
		Expect(source.Close()).To(Succeed())

		Expect(helper.connectToDB(indexedDBPath, true)).To(Succeed())

		rows, err := helper.db.Query("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'llmd'")
		Expect(err).NotTo(HaveOccurred())
		defer rows.Close() //nolint:errcheck
		var indexes []string
		for rows.Next() {
			var name string
			Expect(rows.Scan(&name)).To(Succeed())
			indexes = append(indexes, name)
		}
		Expect(rows.Err()).NotTo(HaveOccurred())
		Expect(indexes).To(ContainElement("idx_llmd_n_gen_tokens"))
	})
})

var _ = Describe("prompt hash index", func() {
	var helper *sqliteHelper

	BeforeEach(func() {
		helper = newSqliteHelper("llmd", false, klog.Background())
	})

	AfterEach(func() {
		helper.closeDB()
	})

	// the table is created here rather than copied from a fixture, so the statements add its only indexes
	connectToSource := func(useInMemory bool, statements ...string) {
		path := filepath.Join(GinkgoT().TempDir(), "source.sqlite3")
		source, err := sql.Open("sqlite3", path)
		Expect(err).NotTo(HaveOccurred())
		for _, statement := range append([]string{helper.getCreateTableQuery()}, statements...) {
			_, err := source.Exec(statement)
			Expect(err).NotTo(HaveOccurred())
		}
		Expect(source.Close()).To(Succeed())

		Expect(helper.connectToDB(path, useInMemory)).To(Succeed())
	}

	indexNames := func() []string {
		rows, err := helper.db.Query("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'llmd'")
		Expect(err).NotTo(HaveOccurred())
		defer rows.Close() //nolint:errcheck
		var indexes []string
		for rows.Next() {
			var name string
			Expect(rows.Scan(&name)).To(Succeed())
			indexes = append(indexes, name)
		}
		Expect(rows.Err()).NotTo(HaveOccurred())
		return indexes
	}

	DescribeTable("should be created in memory when no source index serves prompt lookups",
		func(statements ...string) {
			connectToSource(true, statements...)
			Expect(indexNames()).To(ContainElement("idx_llmd_prompt_hash"))
		},
		Entry("no index"),
		Entry("prompt hash not the first column", "CREATE INDEX source_index ON llmd (n_gen_tokens, prompt_hash)"),
		Entry("partial index", "CREATE INDEX source_index ON llmd (prompt_hash) WHERE n_gen_tokens > 100"),
		Entry("other collation", "CREATE INDEX source_index ON llmd (prompt_hash COLLATE NOCASE)"),
	)

	It("should not be duplicated in memory when a source index serves prompt lookups", func() {
		connectToSource(true, "CREATE INDEX source_index ON llmd (prompt_hash, n_gen_tokens)")
		Expect(indexNames()).To(ConsistOf("source_index"))
	})

	It("should report an error when a source index that does not serve prompt lookups has its name", func() {
		connectToSource(true, "CREATE INDEX idx_llmd_prompt_hash ON llmd (n_gen_tokens)")
		Expect(helper.ensurePromptHashIndex()).To(MatchError(ContainSubstring("already exists")))
	})

	It("should be detected as missing in a file database", func() {
		connectToSource(false)
		Expect(helper.promptLookupUsesIndex()).To(BeFalse())
	})

	It("should be detected in a file database", func() {
		connectToSource(false, helper.getCreatePromptHashIndexQuery())
		Expect(helper.promptLookupUsesIndex()).To(BeTrue())
	})
})

var _ = Describe("gen_tokens format", func() {
	var helper *sqliteHelper

	BeforeEach(func() {
		helper = newSqliteHelper("llmd", false, klog.Background())
	})

	AfterEach(func() {
		helper.closeDB()
	})

	// createDB writes a dataset whose records have the given gen_tokens values, prompt hashes 1, 2, ...
	createDB := func(genTokens ...string) string {
		path := filepath.Join(GinkgoT().TempDir(), "dataset.sqlite3")
		db, err := sql.Open("sqlite3", path)
		Expect(err).NotTo(HaveOccurred())
		_, err = db.Exec(helper.getCreateTableQuery())
		Expect(err).NotTo(HaveOccurred())
		for i, value := range genTokens {
			_, err = db.Exec(helper.getInsertQuery(), []byte{byte(i + 1)}, value, 2)
			Expect(err).NotTo(HaveOccurred())
		}
		Expect(db.Close()).To(Succeed())
		return path
	}

	DescribeTable("should reject a dataset whose gen_tokens has another format when content validation is on",
		func(genTokens string, message string) {
			path := createDB(genTokens)
			helper.validateContent = true
			for _, useInMemory := range []bool{false, true} {
				err := helper.connectToDB(path, useInMemory)
				Expect(err).To(MatchError(ContainSubstring("failed to verify database")))
				Expect(err).To(MatchError(ContainSubstring(message)))
				helper.closeDB()
			}
		},
		Entry("an array of strings", `["Hello", " world"]`, "must be an object with exactly the keys Tokens and Strings"),
		Entry("strings and numbers keys", `{"strings": ["Hello", " world"], "numbers": [9707, 1879]}`,
			`unknown field "numbers"`),
		Entry("empty strings and numbers keys", `{"numbers": [], "strings": []}`, `unknown field "numbers"`),
		Entry("other keys", `{"aaa": [], "bbb": 12}`, `unknown field "aaa"`),
		Entry("an empty object", `{}`, "Tokens or Strings is missing or null"),
		Entry("tokens without strings", `{"Tokens": [9707, 1879]}`, "Tokens or Strings is missing or null"),
		Entry("null strings", `{"Tokens": [], "Strings": null}`, "Tokens or Strings is missing or null"),
		Entry("data after the object", `{"Tokens": [], "Strings": []} {}`, "data after the object"),
		Entry("arrays of different lengths", `{"Tokens": [9707], "Strings": ["Hello", " world"]}`,
			"got 1 tokens and 2 strings"),
	)

	It("should accept empty Tokens and Strings arrays", func() {
		path := createDB(`{"Tokens": [], "Strings": []}`)
		helper.validateContent = true
		Expect(helper.connectToDB(path, false)).To(Succeed())
	})

	It("should accept the format the dataset tool writes", func() {
		genTokens, err := json.Marshal(api.Tokenized{Tokens: []uint32{9707, 1879}, Strings: []string{"Hello", " world"}})
		Expect(err).NotTo(HaveOccurred())
		path := createDB(string(genTokens))
		helper.validateContent = true
		for _, useInMemory := range []bool{false, true} {
			Expect(helper.connectToDB(path, useInMemory)).To(Succeed())
			responses, err := helper.getRandomResponse(common.NewRandom(1, 8080))
			Expect(err).NotTo(HaveOccurred())
			Expect(responses).To(ConsistOf(api.Tokenized{Tokens: []uint32{9707, 1879}, Strings: []string{"Hello", " world"}}))
			helper.closeDB()
		}
	})

	It("should accept an empty dataset", func() {
		path := createDB()
		helper.validateContent = true
		for _, useInMemory := range []bool{false, true} {
			Expect(helper.connectToDB(path, useInMemory)).To(Succeed())
			helper.closeDB()
		}
	})

	const validRecord = `{"Tokens": [9707, 1879], "Strings": ["Hello", " world"]}`
	const malformedRecord = `["Hello", " world"]`

	DescribeTable("should reject a malformed record whatever its position when content validation is on",
		func(path func() string, badID string) {
			helper.validateContent = true
			for _, useInMemory := range []bool{false, true} {
				err := helper.connectToDB(path(), useInMemory)
				Expect(err).To(MatchError(ContainSubstring("record with id " + badID + ":")))
				helper.closeDB()
			}
		},
		Entry("in the first row", func() string { return createDB(malformedRecord, validRecord) }, "1"),
		Entry("in the second row", func() string { return createDB(validRecord, malformedRecord) }, "2"),
	)

	DescribeTable("should start with a malformed record whatever its position when content validation is off",
		func(path func() string) {
			for _, useInMemory := range []bool{false, true} {
				Expect(helper.connectToDB(path(), useInMemory)).To(Succeed())
				helper.closeDB()
			}
		},
		Entry("in the first row", func() string { return createDB(malformedRecord, validRecord) }),
		Entry("in the second row", func() string { return createDB(validRecord, malformedRecord) }),
	)

	It("should accept the example dataset when content validation is on", func() {
		helper.validateContent = true
		for _, useInMemory := range []bool{false, true} {
			Expect(helper.connectToDB(validDBPath, useInMemory)).To(Succeed())
			helper.closeDB()
		}
	})

	DescribeTable("should report a malformed record when it is read with content validation off",
		func(genTokens string, message string) {
			path := createDB(validRecord, genTokens)
			for _, useInMemory := range []bool{false, true} {
				Expect(helper.connectToDB(path, useInMemory)).To(Succeed())
				// "02" is the hex form of the second record's prompt hash, []byte{2}
				_, err := helper.getResponsesForPrompt("02")
				Expect(err).To(MatchError(ContainSubstring(message)))
				helper.closeDB()
			}
		},
		Entry("arrays of different lengths", `{"Tokens": [9707], "Strings": ["Hello", " world"]}`, "got 1 tokens and 2 strings"),
		Entry("empty strings and numbers keys", `{"numbers": [], "strings": []}`, `unknown field "numbers"`),
		Entry("other keys", `{"aaa": [], "bbb": 12}`, `unknown field "aaa"`),
	)
})

var _ = Describe("download custom dataset from HF", Ordered, func() {
	// currently there is only one dataset which is too large
	// once we will create a small sample dataset - restore this test
	XIt("should download and save ds", func() {
		url := "https://huggingface.co/datasets/hf07397/inference-sim-datasets/resolve/91ffa7aafdfd6b3b1af228a517edc1e8f22cd274/huggingface/ShareGPT_Vicuna_unfiltered/conversations.sqlite3"
		downloader := newDsDownloader(klog.Background())
		tempFile := "./ds1.sqlite3"

		if _, err := os.Stat(tempFile); err == nil {
			err := os.Remove(tempFile)
			Expect(err).NotTo(HaveOccurred())
		}
		err := downloader.downloadDataset(context.Background(), url, tempFile)
		Expect(err).NotTo(HaveOccurred())

		err = os.Remove(tempFile)
		Expect(err).NotTo(HaveOccurred())
	})
})

func TestDatasetDownloadFailure(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/unavailable" {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		_, _ = w.Write([]byte("dataset"))
	}))
	defer server.Close()

	for _, tt := range []struct {
		name string
		url  string
	}{
		{name: "transport error", url: "invalid://dataset"},
		{name: "bad status", url: server.URL + "/unavailable"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "dataset.sqlite3")
			downloader := newDsDownloader(klog.Background())
			if err := downloader.downloadDataset(context.Background(), tt.url, path); err == nil {
				t.Fatal("expected download to fail")
			}
			if _, err := os.Stat(path); !os.IsNotExist(err) {
				t.Fatalf("destination after failed download: %v; want file not to exist", err)
			}
			if err := downloader.downloadDataset(context.Background(), server.URL, path); err != nil {
				t.Fatal(err)
			}
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if string(data) != "dataset" {
				t.Fatalf("retry downloaded %q; want %q", data, "dataset")
			}
		})
	}
}
