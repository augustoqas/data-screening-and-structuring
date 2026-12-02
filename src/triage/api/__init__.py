"""HTTP service around the triage pipeline (phase 4).

``create_app`` builds the FastAPI application (optionally with an injected service, which the
tests use); the ready-made instance is ``triage.api.app.app``, which is what uvicorn serves.
Storage lives behind the :class:`~triage.api.store.MessageStore` protocol, so the in-memory
store here can be swapped for a SQLite one (issue #17) without touching the routes.

``app`` itself is deliberately not re-exported here: it would shadow the ``triage.api.app``
submodule as a package attribute.
"""

from triage.api.app import create_app

__all__ = ["create_app"]
