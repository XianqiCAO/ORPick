"""Bounded provider failure facts, with credentials and request content omitted."""
from __future__ import annotations

import json
import re
from typing import Any


def model_error_metadata(exc: Exception, *, secrets=()) -> dict[str, Any]:
    def clean(value):
        text = str(value)
        for secret in secrets:
            if secret:
                text = text.replace(str(secret), '[REDACTED]')
        text = re.sub(r'(?i)(bearer\s+)[^\s"\',}]+', r'\1[REDACTED]', text)
        text = re.sub(r'(?i)((?:api[_-]?key|access[_-]?token|authorization|password)\s*[=:]\s*)[^\s,;}]+',
                      r'\1[REDACTED]', text)
        return text[:4000]

    def unpack(body, depth=0):
        if depth > 4:
            return []
        if isinstance(body, str):
            try:
                return unpack(json.loads(body), depth+1)
            except (ValueError, TypeError):
                return [{'message':clean(body)}]
        if not isinstance(body, dict):
            return []
        # Some OpenAI-compatible gateways wrap the upstream JSON error in a string-valued `cause`.
        # Retain only error facts; never echoed input/messages or raw headers.
        details = {k:clean(body[k]) for k in ('code','type','message','param','detail','status')
                   if body.get(k) is not None and isinstance(body[k], (str,int,float,bool))}
        chain = [details] if details else []
        for name in ('error','cause'):
            if name in body:
                chain.extend(unpack(body[name],depth+1))
        return chain

    chain = unpack(getattr(exc, 'body', None)) or [{'message':clean(str(exc))}]
    details = chain[0]
    response = getattr(exc, 'response', None)
    headers = getattr(response, 'headers', {})
    names = {'retry-after','retry-after-ms','x-request-id','request-id','x-trace-id',
             'x-maas-request-id','x-llm-request-id',
             'x-ratelimit-limit-requests','x-ratelimit-remaining-requests',
             'x-ratelimit-reset-requests','x-ratelimit-limit-tokens',
             'x-ratelimit-remaining-tokens','x-ratelimit-reset-tokens'}
    safe_headers = {k.lower():clean(v) for k,v in headers.items() if k.lower() in names}
    cause = getattr(exc, '__cause__', None)
    status = getattr(exc, 'status_code', None)
    message = json.dumps(chain, ensure_ascii=False).lower()
    context = any(s in message for s in ('context length','context_length','context window',
                  'maximum context','too many tokens','上下文','token limit','input is too long'))
    quota = any(s in message for s in ('rate limit','rate_limit','too many requests','限流','请求频繁'))
    local_category = getattr(exc, 'category', None)
    local_failure = local_category in {'local_admission_state_error', 'local_admission_coordination_error'}
    category = (local_category if local_failure else 'context_limit' if context else 'rate_limit' if status == 429 or quota
                else 'gateway_unavailable' if status == 503 else 'gateway_timeout' if status == 504
                else 'client_timeout' if type(exc).__name__ == 'APITimeoutError'
                else 'admission_timeout' if type(exc).__name__ == 'AdmissionTimeout'
                else 'bad_request' if status == 400 else 'model_request_error')
    context_counts={}
    for key,pattern in (
        ('context_limit_tokens',r'maximum context length is (\d+)'),
        ('requested_total_tokens',r'requested (\d+) tokens'),
        ('input_tokens',r'\((\d+) in the messages'),
        ('output_limit_tokens',r'(\d+) in the completion')):
        match=re.search(pattern,message)
        if match:context_counts[key]=int(match.group(1))
    return {'error_type':type(exc).__name__, 'http_status':status,
            'provider_error':details, 'error_chain':chain,
            'request_id':clean(getattr(exc, 'request_id', '') or safe_headers.get('request-id',safe_headers.get('x-llm-request-id',''))),
            'response_headers':safe_headers, 'error_category':category,
            'cause_type':type(cause).__name__ if cause is not None else None,
            'context_counts':context_counts,
            'billing_unknown':True,
            **({'local_infrastructure_failure': True,
                'admission_version': getattr(exc, 'admission_version', None)} if local_failure else {})}
