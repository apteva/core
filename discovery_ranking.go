package core

import (
	"os"
	"strings"
	"sync"
)

// Ranking is confined to each thread and each index revision. Only a
// successful dispatch supplies evidence. Never turn a miss into a hit.
type discoveryUsage struct {
	mu       sync.Mutex
	revision uint64
	calls    map[string]uint8
}

func (u *discoveryUsage) success(revision uint64, name string) {
	if os.Getenv("APTEVA_DISCOVERY_USAGE") != "1" {
		return
	}
	u.mu.Lock()
	defer u.mu.Unlock()
	if u.revision > revision {
		return
	}
	if u.revision != revision || u.calls == nil {
		u.calls = map[string]uint8{}
		u.revision = revision
	}
	if u.calls[name] < 4 {
		u.calls[name]++
	}
}

func (u *discoveryUsage) snapshot(revision uint64) map[string]uint8 {
	if os.Getenv("APTEVA_DISCOVERY_USAGE") != "1" {
		return nil
	}
	u.mu.Lock()
	defer u.mu.Unlock()
	if u.revision != revision {
		return nil
	}
	out := make(map[string]uint8, len(u.calls))
	for k, v := range u.calls {
		out[k] = v
	}
	return out
}

// Normalize generic action vocabulary in descriptive searches only. Never
// translate identifiers, infer a permission, or select an app from user text.
var actionVocabulary = map[string]string{
	"lire": "read", "consulter": "read", "consulta": "read", "consultar": "read", "leer": "read", "ler": "read", "lesen": "read", "ver": "read",
	"buscar": "search", "chercher": "search", "rechercher": "search", "suchen": "search", "pesquisar": "search",
	"lister": "list", "listar": "list", "auflisten": "list",
	"créer": "create", "creer": "create", "crear": "create", "criar": "create", "erstellen": "create",
	"modifier": "update", "mettre": "update", "actualizar": "update", "actualiza": "update", "atualizar": "update", "ändern": "update", "modificar": "update",
	"supprimer": "delete", "eliminar": "delete", "borrar": "delete", "excluir": "delete", "löschen": "delete",
	"publier": "publish", "publicar": "publish", "publica": "publish", "veröffentlichen": "publish",
	"envoyer": "send", "enviar": "send", "senden": "send",
	"fichier": "file", "fichiers": "file", "archivo": "file", "archivos": "file", "ficheiro": "file", "datei": "file",
	"client": "customer", "cliente": "customer", "kunde": "customer", "solde": "balance", "saldo": "balance",
	"quota": "quota", "cuota": "quota", "almacenamiento": "storage", "stockage": "storage", "espace": "workspace", "espacio": "workspace",
}

func discoveryAction(terms []string) ToolAccessClass {
	var found ToolAccessClass
	for _, term := range terms {
		var action ToolAccessClass
		switch term {
		case "create", "add", "publish", "send", "upload":
			action = ToolAccessCreate
		case "update", "edit", "assign", "rename", "change":
			action = ToolAccessUpdate
		case "delete", "remove", "destroy":
			action = ToolAccessDelete
		case "execute", "run", "deploy":
			action = ToolAccessExecute
		case "read", "list", "search", "lookup", "find":
			action = ToolAccessRead
		default:
			continue
		}
		if found != "" && found != action {
			return ""
		}
		found = action
	}
	return found
}

func requiredParameters(schema map[string]any) []string {
	var names []string
	switch required := schema["required"].(type) {
	case []any:
		if len(required) > 128 {
			return nil
		}
		for _, v := range required {
			if name, ok := v.(string); ok {
				names = append(names, name)
			}
		}
	case []string:
		if len(required) > 128 {
			return nil
		}
		names = required
	}
	for _, name := range names {
		if len(name) > 128 {
			return nil
		}
	}
	return names
}

func requiredParameterTerms(schema map[string]any) map[string]int {
	names := requiredParameters(schema)
	if len(names) == 0 {
		return nil
	}
	return discoveryTokens(strings.Join(names, " "))
}
