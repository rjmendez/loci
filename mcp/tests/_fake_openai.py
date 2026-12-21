"""A fake for the one transport llm_gateway uses (``urllib.request.urlopen``): records requests, answers in the
OpenAI shape. The client, the gateway and the code under test all run for real."""
import io
import json
import urllib.error
import urllib.request


class _Resp(io.BytesIO):
    status = 200


def chat_reply(content="", *, reasoning=None, prompt_tokens=0):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning"] = reasoning
    return {"choices": [{"message": message}], "usage": {"prompt_tokens": prompt_tokens}}


def embed_reply(vectors):
    return {"data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)]}


class FakeOpenAI:
    """``replies`` are used in order, the last one repeating. A reply is a dict (200), an int (that HTTP status),
    an exception (raised), or a callable ``(url, body) -> one of those``."""

    def __init__(self, monkeypatch, *replies):
        self.replies = list(replies)
        self.calls = []        # {"url", "body", "headers", "timeout"}
        monkeypatch.setattr(urllib.request, "urlopen", self._urlopen)

    def _urlopen(self, req, timeout=None):
        url = req.full_url
        body = json.loads(req.data) if req.data else None
        self.calls.append({"url": url, "body": body, "timeout": timeout,
                           "headers": {k.lower(): v for k, v in req.header_items()}})
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(reply):
            reply = reply(url, body)
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, int):
            raise urllib.error.HTTPError(url, reply, "error", {}, io.BytesIO(b"boom"))
        return _Resp(json.dumps(reply).encode())
