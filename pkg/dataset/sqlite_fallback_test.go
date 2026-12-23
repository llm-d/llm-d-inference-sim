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

package dataset

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
)

// The tests here are not in the Ginkgo suite of the package, which needs Docker.

const (
	fallbackSeed = 1
	// missingPrompt is not the prompt of any record
	missingPrompt = 0
	// tableColumns is the least that verifyDB accepts
	tableColumns = "id INTEGER, prompt_hash BLOB, gen_tokens JSON, n_gen_tokens INTEGER"
)

var createLLMDTable = newSqliteHelper("llmd", false, logr.Discard()).getCreateTableQuery() + ";"

// insertRecords returns statements that insert records 1 to 5 with the given ids. Their lengths are 2.5,
// 3, 3, 7 and unknown. The prompt of a record is its number, and so is every token of its response.
func insertRecords(table, unknown string, ids ...string) string {
	var statements strings.Builder
	for i, length := range []string{"2.5", "3", "3", "7", unknown} {
		record, n := uint32(i+1), []int{2, 3, 3, 7, 7}[i]
		genTokens, _ := json.Marshal(api.Tokenized{Tokens: slices.Repeat([]uint32{record}, n), Strings: slices.Repeat([]string{"w"}, n)})
		fmt.Fprintf(&statements, "INSERT INTO %s (id, prompt_hash, gen_tokens, n_gen_tokens) VALUES (%s, X'%x', '%s', %s);",
			table, ids[i], getInputHash([]uint32{record}), genTokens, length)
	}
	return statements.String()
}

// insertMany returns a statement that inserts records with an n_gen_tokens of 1 to 100 and one response token
func insertMany(records int) string {
	return fmt.Sprintf(`WITH RECURSIVE r(id) AS (SELECT 1 UNION ALL SELECT id + 1 FROM r WHERE id < %d)
		INSERT INTO llmd SELECT id, X'00', '{"Tokens":[1],"Strings":["w"]}', id %% 100 + 1 FROM r;`, records)
}

// openDataset opens a new database that the script creates
func openDataset(tb testing.TB, script, tableName string, useInMemory bool) *CustomDataset {
	tb.Helper()
	path := createDatabase(tb, script)
	ds := &CustomDataset{}
	if err := ds.Init(context.Background(), logr.Discard(), common.NewRandom(fallbackSeed, 8080), path, tableName,
		useInMemory, false, 1024, tokenizer.NewSimpleTokenizer()); err != nil {
		tb.Fatal(err)
	}
	tb.Cleanup(ds.sqliteHelper.closeDB)
	return ds
}

func createDatabase(tb testing.TB, script string) string {
	tb.Helper()
	path := filepath.Join(tb.TempDir(), "dataset.sqlite3")
	db, err := sql.Open("sqlite3", "file:"+path)
	if err != nil {
		tb.Fatal(err)
	}
	_, err = db.Exec(script)
	if err := errors.Join(err, db.Close()); err != nil {
		tb.Fatal(err)
	}
	return path
}

// selectRecord returns the record that the response to the prompt comes from
func selectRecord(ds *CustomDataset, prompt uint32, maxTokens int64, ignoreEOS bool) (uint32, error) {
	req := &api.TextCompletionsRequest{}
	req.MaxTokens = &maxTokens
	req.IgnoreEOS = ignoreEOS
	req.SetTokenizedPrompt(&api.Tokenized{Tokens: []uint32{prompt}})
	response, _, err := ds.GetResponseTokens(req)
	if err != nil {
		return 0, err
	}
	if n := response.Length(); n > int(maxTokens) || (ignoreEOS && n < int(maxTokens)) {
		return 0, fmt.Errorf("response has %d tokens with max_tokens=%d, ignore_eos=%t", n, maxTokens, ignoreEOS)
	}
	return response.Tokens[0], nil
}

func TestFallbackSelection(t *testing.T) {
	ids := []string{"1", "2", "3", "4", "5"}
	tests := []struct {
		name      string
		tableName string
		script    string
		// fileOnly is set for a table that the in-memory copy, with the schema of the dataset tool, rejects
		fileOnly bool
		// noRowid is set for records that are read by position
		noRowid bool
	}{
		{name: "sparse ids", tableName: `"my-data"`,
			script: newSqliteHelper(`"my-data"`, false, logr.Discard()).getCreateTableQuery() + ";" +
				insertRecords(`"my-data"`, "'text'", "9007199254740993", "-5", "40", "7", "0")},
		{name: "repeated ids", tableName: "llmd", fileOnly: true,
			script: "CREATE TABLE llmd (" + tableColumns + ");" + insertRecords("llmd", "NULL", "7", "7", "NULL", "NULL", "'x'")},
		{name: "columns named rowid and TRUE", tableName: "llmd", fileOnly: true, noRowid: true,
			script: "CREATE TABLE llmd (" + tableColumns + `, rowid TEXT, "TRUE" INTEGER DEFAULT 0);` +
				insertRecords("llmd", "NULL", ids...)},
		{name: "table without rowid", tableName: "llmd", fileOnly: true, noRowid: true,
			script: "CREATE TABLE llmd (" + tableColumns + `, "TRUE" INTEGER DEFAULT 0, PRIMARY KEY (id)) WITHOUT ROWID;` +
				insertRecords("llmd", "NULL", ids...)},
		{name: "view that repeats a rowid", tableName: "llmd", fileOnly: true, noRowid: true,
			script: "CREATE TABLE source (" + tableColumns + "); CREATE TABLE parent AS SELECT 1 AS one;" +
				"CREATE VIEW llmd AS SELECT parent.rowid AS rowid, source.* FROM parent JOIN source;" +
				insertRecords("source", "NULL", ids...)},
	}
	selections := []struct {
		maxTokens int64
		ignoreEOS bool
		// matching has the records to select from, in the order of the index
		matching []uint32
	}{
		{maxTokens: 3, matching: []uint32{1, 2, 3}},
		{maxTokens: 3, ignoreEOS: true, matching: []uint32{2, 3}},
		// no record is this short, so all of them match
		{maxTokens: 1, matching: []uint32{1, 2, 3, 4, 5}},
	}
	for _, tt := range tests {
		for _, useInMemory := range []bool{false, true} {
			if useInMemory && tt.fileOnly {
				continue
			}
			t.Run(fmt.Sprintf("%s/in-memory=%t", tt.name, useInMemory), func(t *testing.T) {
				ds := openDataset(t, tt.script, tt.tableName, useInMemory)
				if ds.sqliteHelper.hasRowid == tt.noRowid {
					t.Fatalf("hasRowid = %t", ds.sqliteHelper.hasRowid)
				}
				// makes the same draws as the dataset, one per request, each uniform over the matching records
				random := common.NewRandom(fallbackSeed, 8080)
				for range 20 {
					for _, selection := range selections {
						want := selection.matching[random.RandomInt(0, len(selection.matching)-1)]
						got, err := selectRecord(ds, missingPrompt, selection.maxTokens, selection.ignoreEOS)
						if err != nil || got != want {
							t.Fatalf("max_tokens=%d, ignore_eos=%t: record %d, %v; want %d",
								selection.maxTokens, selection.ignoreEOS, got, err, want)
						}
					}
				}
			})
		}
	}
}

func TestLengthIndexLifetime(t *testing.T) {
	script := createLLMDTable + insertRecords("llmd", "'text'", "1", "2", "3", "4", "5")
	// in memory, so that the test can change the table
	ds := openDataset(t, script, "llmd", true)
	s := ds.sqliteHelper
	execute := func(statement string) {
		t.Helper()
		if _, err := s.db.Exec(statement); err != nil {
			t.Fatal(err)
		}
	}
	expect := func(prompt, want uint32, wantIndexed bool) {
		t.Helper()
		got, err := selectRecord(ds, prompt, 7, true)
		if indexed := s.byLength != nil; err != nil || got != want || indexed != wantIndexed {
			t.Fatalf("record %d, %v, indexed = %t; want %d, %t", got, err, indexed, want, wantIndexed)
		}
	}

	expect(1, 1, false)

	// a failed scan is retried
	execute("ALTER TABLE llmd RENAME COLUMN n_gen_tokens TO hidden")
	if _, err := selectRecord(ds, missingPrompt, 7, true); err == nil || s.byLength != nil {
		t.Fatalf("error = %v, index = %v; want an error and no index", err, s.byLength)
	}
	execute("ALTER TABLE llmd RENAME COLUMN hidden TO n_gen_tokens")
	expect(missingPrompt, 4, true)

	// another database gets its own index
	if err := s.connectToDB(createDatabase(t, script+"DELETE FROM llmd WHERE id <> 2"), true); err != nil {
		t.Fatal(err)
	}
	expect(2, 2, false)
	expect(missingPrompt, 2, true)

	// a record that is gone is an error, not an empty dataset
	execute("DELETE FROM llmd")
	if _, err := selectRecord(ds, missingPrompt, 7, true); !errors.Is(err, sql.ErrNoRows) {
		t.Fatalf("error = %v; want %v", err, sql.ErrNoRows)
	}
}

func TestFallbackConcurrently(t *testing.T) {
	ds := openDataset(t, createLLMDTable+insertMany(10_000), "llmd", false)
	indexes := make([]*indexedRecord, 8)
	var wg sync.WaitGroup
	for i := range indexes {
		wg.Go(func() {
			index, err := ds.sqliteHelper.getLengthIndex()
			if err != nil {
				t.Error(err)
				return
			}
			indexes[i] = &index[0]
			if _, err := selectRecord(ds, missingPrompt, 10, true); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	for _, index := range indexes {
		if index != indexes[0] {
			t.Fatal("concurrent prompts do not share one scan")
		}
	}
}

// BenchmarkFallback measures a prompt that is not in the dataset, once the length index is built
func BenchmarkFallback(b *testing.B) {
	for _, records := range []int{1_000, 10_000} {
		b.Run(fmt.Sprintf("records=%d", records), func(b *testing.B) {
			// Keep the prompt lookup from scanning the table on every miss.
			script := createLLMDTable + insertMany(records) + "CREATE INDEX by_prompt ON llmd(prompt_hash);"
			ds := openDataset(b, script, "llmd", false)
			if _, err := selectRecord(ds, missingPrompt, 50, false); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := selectRecord(ds, missingPrompt, 50, false); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
