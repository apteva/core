package core

import (
	"fmt"
	"strings"
	"unicode/utf8"
)

// DirectoryDiagnostics describes the stable policy directory in the prompt.
// Search activations and workflow pins can also be present in the native
// manifest. They don't rewrite the cached prefix on every tool call.
type DirectoryDiagnostics struct {
	DirectoryToolCount int    `json:"directory_tool_count"`
	DirectoryFormat    string `json:"directory_format"`
	DirectoryChars     int    `json:"directory_chars"`
}

type toolDirectory struct {
	DirectoryDiagnostics
	revision                    uint64
	schemaTokens, total, always int
	eager                       bool
	servers, text               string
}

func (d *toolDirectory) diagnostics() DirectoryDiagnostics {
	if d == nil {
		return DirectoryDiagnostics{DirectoryFormat: "none"}
	}
	return d.DirectoryDiagnostics
}

// Only the owning loop builds or replaces this snapshot. Read the revision
// first so a concurrent change during projection triggers another refresh.
func (t *Thinker) loadToolDirectory() {
	revision := t.toolIndex.Revision()
	catalog := computeMCPCatalog(t.toolIndex, t.catalogScope())
	t.directory = renderToolDirectory(catalog)
	t.directory.revision = revision
}

func (t *Thinker) refreshToolDirectory() {
	d := t.directory
	if d == nil || t.rebuildPrompt == nil || len(t.messages) == 0 ||
		(d.revision == t.toolIndex.Revision() && d.eager == isEagerMode(d.schemaTokens)) {
		return
	}
	// Restored threads can have a context block after the static prompt.
	suffix, ok := strings.CutPrefix(t.messages[0].Content, t.rebuildPrompt(""))
	t.loadToolDirectory()
	prompt := t.rebuildPrompt("")
	if ok {
		prompt += suffix
	}
	t.messages[0].Content = prompt
}

const directoryIntro = "\n\n[TOOL DIRECTORY]\nOnly some of these tools are in your tool list. Use visible tools directly. If an action needs a missing tool, call search_tools with its name or what you need before concluding you cannot do it or asking the user to do it manually.\n"

func (d *toolDirectory) prompt(includeServers bool) string {
	if d == nil {
		return ""
	}
	if includeServers {
		return d.servers + d.text
	}
	return d.text
}

func renderToolDirectory(catalog []MCPServerInfo) *toolDirectory {
	d := &toolDirectory{}
	d.DirectoryFormat = "none"
	for _, s := range catalog {
		d.schemaTokens += s.SchemaTokens
		d.total += s.ToolCount
		d.always += s.AlwaysCount
		d.DirectoryToolCount += s.DeferredCount
	}
	d.eager = isEagerMode(d.schemaTokens)
	if !d.eager {
		d.DirectoryToolCount = d.total - d.always
	}
	if d.total == 0 {
		return d
	}
	if d.DirectoryToolCount > 0 {
		d.text, d.DirectoryFormat = directoryListing(catalog, d.eager, d.DirectoryToolCount)
		d.DirectoryChars = utf8.RuneCountInString(d.text)
	}
	// Keep main's server overview and leader delegation guidance when
	// space permits. Never duplicate the fallback or exceed the shared cap.
	if d.DirectoryFormat != "servers" {
		var b strings.Builder
		b.WriteString("\n\n[AVAILABLE MCP SERVERS]\n")
		if d.DirectoryToolCount == 0 {
			b.WriteString("These servers are attached and ALL their tools are already in your tool list — call them directly.\n")
		}
		b.WriteString("New workers inherit delegable capabilities automatically. Explicit tools or MCP scopes narrow access.\n")
		for _, s := range catalog {
			fmt.Fprintf(&b, "- %s (%d tools: %d always, %d automatic, %d deferred)\n", s.Name, s.ToolCount, s.AlwaysCount, s.ToolCount-s.AlwaysCount-s.DeferredCount, s.DeferredCount)
			if b.Len()+len(d.text) > toolDirectoryMaxChars {
				return d
			}
		}
		d.servers = b.String()
	}
	return d
}

// Bound the whole section in bytes (also a conservative character cap).
// Never truncate a name, split UTF-8 or present a partial list as complete.
func directoryListing(catalog []MCPServerInfo, eager bool, count int) (string, string) {
	for _, format := range []string{"summaries", "names"} {
		var b strings.Builder
		b.WriteString(directoryIntro)
		listed := 0
		for _, s := range catalog {
			for _, tool := range s.Tools {
				if tool.Always || eager && !tool.Deferred {
					continue
				}
				b.WriteString("- ")
				b.WriteString(tool.Name)
				if format == "summaries" && tool.Summary != "" {
					b.WriteString(": ")
					b.WriteString(tool.Summary)
				}
				b.WriteByte('\n')
				listed++
				if b.Len() > toolDirectoryMaxChars {
					break
				}
			}
			if b.Len() > toolDirectoryMaxChars {
				break
			}
		}
		if listed == count && b.Len() <= toolDirectoryMaxChars {
			return b.String(), format
		}
	}

	var b strings.Builder
	b.WriteString(directoryIntro)
	fmt.Fprintf(&b, "Searchable tools by MCP server (%d total)\n", count)
	omitted, remaining := 0, count
	for _, s := range catalog {
		n := s.DeferredCount
		if !eager {
			n = s.ToolCount - s.AlwaysCount
		}
		if n == 0 && len(s.Tools) > 0 {
			continue
		}
		line := fmt.Sprintf("- %s (%d searchable)\n", s.Name, n)
		if s.AlwaysCount > 0 {
			line = fmt.Sprintf("- %s (%d always, %d searchable)\n", s.Name, s.AlwaysCount, n)
		}
		// Reserve room for aggregate counts even with thousands of servers.
		if b.Len()+len(line)+96 > toolDirectoryMaxChars {
			omitted++
			continue
		}
		b.WriteString(line)
		remaining -= n
	}
	if omitted > 0 {
		fmt.Fprintf(&b, "- Additional servers: %d (searchable tools: %d)\n", omitted, remaining)
	}
	return b.String(), "servers"
}
