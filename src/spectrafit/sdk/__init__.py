"""The `sdk` unit: provisional public API for plugin authors.

The sdk is provisional: a name in it may change in any release until a plugin has been
written against it alone.

A unit without steps: it registers no `Step`, so the MCP door generates no tools from it, and it is
not one of the eight activity units. It holds one module, `spectrafit.sdk.testing`, which
re-exports the sameness check of signals. It adds no plugin contract; it imports only
`spectrafit.project.sameness`. Nothing is re-exported here; import the module you need.
"""
