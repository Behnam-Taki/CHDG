"""Stateless adapter for a provider exposing the chat/completions JSON contract."""
import json
import os
import sys
import urllib.request
from urllib.parse import urlsplit
from urllib.error import HTTPError


def main():
    url = os.environ["PILOT_CHAT_URL"]
    model = os.environ["PILOT_MODEL"]
    key = os.environ["PILOT_API_KEY"]
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.username or parts.password:
        raise ValueError("Set PILOT_CHAT_URL to the full HTTPS endpoint without embedded credentials.")
    prompt = sys.stdin.read()
    if not prompt.strip():
        raise ValueError("No prompt provided.")
    body = json.dumps(dict(model=model, messages=[dict(role="user",content=prompt)])).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={
        "Content-Type":"application/json", "Authorization":"Bearer "+key})
    # Keep one explicit endpoint. Redirecting an authenticated POST is unnecessary.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None
    client = urllib.request.build_opener(NoRedirect)
    try:
        with client.open(request, timeout=140) as res:
            output = json.load(res)["choices"][0]["message"]["content"]
    except HTTPError as err:
        raise SystemExit(f"Model endpoint returned HTTP {err.code}.") from None
    if not isinstance(output,str) or not output.strip():
        raise ValueError("Model endpoint returned no response text.")
    sys.stdout.write(output)


if __name__=="__main__":
    main()
