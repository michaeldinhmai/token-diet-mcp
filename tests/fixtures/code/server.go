package main
import (
  "fmt"
  log "github.com/x/log"
  "github.com/y/z/v2"
)
// Server does things.
type Server struct { a int }
// Start starts.
func (s *Server) Start(port int) error { fmt.Println(port); return nil }
func New() *Server { return nil }
