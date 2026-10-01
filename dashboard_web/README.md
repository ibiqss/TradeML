# Dashboard web layer

`main.py` exposes read-only FastAPI/Jinja routes. `data_layer.py` reads
normalized research/runtime snapshots; it must not execute research, promote a
candidate, start/stop a runtime, or submit an order.

Templates live in `templates/`, browser assets in `static/`. Keep operational
actions out of this application boundary.

