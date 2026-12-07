import mock_llm
from llm_client import call_llm

mock_llm.post = lambda *args, **kwargs: mock_llm.Response(
    400,
    {"error": {"message": "Bad Request"}}
)

try:
    call_llm([{"role": "user", "content": "Hello"}])
except RuntimeError as error:
    print(error)