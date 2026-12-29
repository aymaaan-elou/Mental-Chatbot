"""Person 2: offline academic safety-routing and verification prototype."""
from .router import route, decide_route
from .response_verifier import check_response
__all__=["route", "decide_route", "check_response"]
