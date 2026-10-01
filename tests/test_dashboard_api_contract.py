from dashboard_web.main import app


def test_dashboard_read_routes_are_present_and_read_only():
    route_map = {route.path: set(getattr(route, "methods", set())) for route in app.routes}
    expected = {
        "/api/dashboard/overview",
        "/api/shadow/summary",
        "/api/live/summary",
        "/api/research/candidates",
        "/api/research/candidates/{candidate_id}",
        "/api/research/candidates/{candidate_id}/evidence",
        "/api/research/artifact",
        "/api/audit/events",
        "/api/data-health",
    }
    assert expected.issubset(route_map)
    for path in expected:
        assert "GET" in route_map[path]
        assert "POST" not in route_map[path]


def test_dashboard_pages_do_not_expose_deploy_controls_in_route_surface():
    route_map = {route.path: set(getattr(route, "methods", set())) for route in app.routes}
    unsafe_paths = [path for path in route_map if any(token in path.lower() for token in ("deploy", "start", "stop", "order"))]
    assert unsafe_paths == []
