"""Unified text/image model router with local-first fallback.

Priority is deliberately local-first: Ollama on the desktop PC, then any
configured free/API provider (Gemini Flash, Groq, OpenAI-compatible). Nothing is
hardcoded to a paid provider, and a missing model produces an actionable message
instead of an exception trace inside a browser cycle.

No new third-party dependency is required: HTTP calls use stdlib urllib.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import logging
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("BrowserClaw.models")

BASE = Path(__file__).resolve().parents[1]
CONFIG_PATH = BASE / "config" / "models.json"
DEFAULT_CONFIG: Dict[str, Any] = {
    "text": {
        "provider_order": ["ollama", "gemini", "groq", "openai_compatible"],
    },
    "image": {
        "provider_order": ["gemini_flash_image", "ollama_vision"],
        "fallback_file": "data/default_banner.png",
    },
    "providers": {
        "ollama": {
            "base_url": "http://127.0.0.1:11434",
            "model": "llama3.2",
            "image_model": "llava",
        },
        "gemini": {
            "model": "gemini-2.0-flash",
            "api_key_env": "GEMINI_API_KEY",
        },
        "gemini_flash_image": {
            "model": "gemini-2.0-flash-preview-image-generation",
            "api_key_env": "GEMINI_API_KEY",
        },
        "groq": {
            "model": "llama-3.3-70b-versatile",
            "api_key_env": "GROQ_API_KEY",
        },
        "openai_compatible": {
            "base_url": "https://api.openai.com/v1",
            "model": "gpt-4o-mini",
            "api_key_env": "OPENAI_API_KEY",
        },
        "ollama_vision": {
            "base_url": "http://127.0.0.1:11434",
            "model": "llava",
        },
    },
}


class ModelNotConfigured(RuntimeError):
    """Raised when no usable text or image provider is available."""

    def __init__(self, message: str, guidance: str = ""):
        super().__init__(message)
        self.guidance = guidance


def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_SECRET_HEADERS = frozenset({
    "authorization", "proxy-authorization", "x-goog-api-key", "api-key",
    "cookie", "set-cookie",
})


def safe_detail(exc: BaseException) -> str:
    """Strip credentials from an error before it reaches a log or status."""
    text = str(exc)
    text = re.sub(r"(?i)(bearer\s+)\S+", r"\1<redacted>", text)
    text = re.sub(r"(?i)((?:api[_-]?key|token|key)=)[^&\s]+", r"\1<redacted>", text)
    text = re.sub(r"(?i)(https?://)[^/@\s]+@", r"\1<redacted>@", text)
    return text[:160]


def _checked_url(raw: str, *, ollama: bool = False) -> str:
    """Validate an outbound model URL before any request or redirect.

    Only HTTPS to globally routable hosts may receive an API key. Ollama is the
    single exception: a local loopback HTTP endpoint is permitted because it
    carries no credential and sends only the prompt.
    """
    text = str(raw or "").strip()
    if not text:
        raise ValueError("empty model endpoint")
    parts = urllib.parse.urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"unsupported model endpoint scheme {parts.scheme!r}")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("model endpoint must not carry credentials or a query")
    host = parts.hostname.lower().strip("[]")
    if ollama:
        if host not in _LOOPBACK_HOSTS:
            raise ValueError("Ollama endpoint must be on loopback")
        try:
            port = parts.port or (443 if parts.scheme == "https" else 80)
        except ValueError as exc:
            raise ValueError("invalid model endpoint port") from exc
    else:
        if parts.scheme != "https":
            raise ValueError("only https:// model endpoints are allowed")
        try:
            port = parts.port or 443
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except (socket.gaierror, ValueError) as exc:
            raise ValueError(f"cannot resolve model endpoint: {safe_detail(exc)}") from exc
        for info in infos:
            address = info[4][0]
            try:
                ip = ipaddress.ip_address(address)
            except ValueError:
                raise ValueError("model endpoint resolved to an invalid address")
            if not ip.is_global:
                raise ValueError("model endpoint resolves to a private address")
    netloc = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    return urllib.parse.urlunsplit(
        (parts.scheme, netloc, parts.path or "/", "", ""))


class _NoLeakRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse unsafe redirects and strip credentials on cross-origin hops."""

    def __init__(self, *, ollama: bool = False):
        self.ollama = ollama

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        _checked_url(target, ollama=self.ollama)  # raises on hostile redirect
        outgoing = super().redirect_request(req, fp, code, msg, headers, newurl)
        if outgoing is None:
            return None
        source = urllib.parse.urlsplit(req.full_url)
        dest = urllib.parse.urlsplit(target)
        source_origin = (source.scheme, source.hostname, source.port)
        dest_origin = (dest.scheme, dest.hostname, dest.port)
        if source_origin != dest_origin:
            for name in list(outgoing.headers):
                if name.lower() in _SECRET_HEADERS:
                    outgoing.remove_header(name)
            logger.warning("Stripped credentials on model redirect to %s",
                           urllib.parse.urlsplit(target).hostname)
        return outgoing


def _opener(*, ollama: bool = False) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_NoLeakRedirect(ollama=ollama))


def _post_json(url: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None,
               timeout: float = 45.0, *, ollama: bool = False) -> Dict[str, Any]:
    endpoint = _checked_url(url, ollama=ollama)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(endpoint, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        req.add_header(key, value)
    with _opener(ollama=ollama).open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _get_json(url: str, headers: Optional[Dict[str, str]] = None,
              timeout: float = 8.0, *, ollama: bool = False) -> Dict[str, Any]:
    endpoint = _checked_url(url, ollama=ollama)
    req = urllib.request.Request(endpoint, method="GET")
    for key, value in (headers or {}).items():
        req.add_header(key, value)
    with _opener(ollama=ollama).open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


class ModelRouter:
    """Resolve and call the first available provider for the requested kind."""

    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = Path(config_path) if config_path else CONFIG_PATH
        self.config = self._load()

    def _load(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict):
                return _deep_merge(DEFAULT_CONFIG, data)
        except Exception as exc:
            logger.info("Using default model config (%s)", exc)
        return json.loads(json.dumps(DEFAULT_CONFIG))

    def save(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            json.dumps(self.config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        logger.info("Saved model config to %s", self.config_path)

    def provider_config(self, name: str) -> Dict[str, Any]:
        return dict((self.config.get("providers") or {}).get(name) or {})

    def order(self, kind: str) -> List[str]:
        return [str(p) for p in (self.config.get(kind, {}) or {}).get("provider_order", [])]

    def set_provider(self, kind: str, provider: str, *, model: str = "",
                     api_key_env: str = "", base_url: str = "") -> None:
        """Put a provider first in the chain and update its settings."""
        if kind not in ("text", "image"):
            raise ValueError("kind must be 'text' or 'image'")
        section = self.config.setdefault(kind, {})
        order = [str(p) for p in section.get("provider_order", [])]
        order = [provider] + [p for p in order if p != provider]
        section["provider_order"] = order
        providers = self.config.setdefault("providers", {})
        target = dict(providers.get(provider) or {})
        if model:
            target["model"] = model
        if api_key_env:
            target["api_key_env"] = api_key_env
        if base_url:
            _checked_url(base_url, ollama="ollama" in provider)
            target["base_url"] = base_url
        providers[provider] = target
        self.save()

    @staticmethod
    def guidance(kind: str) -> str:
        if kind == "text":
            return "\n".join([
                "No text model available. Pick one:",
                "  1) Ollama on this PC:  ollama pull llama3.2",
                "  2) Gemini Flash:       export GEMINI_API_KEY=...",
                "  3) Groq:               export GROQ_API_KEY=...",
                "  4) Configure:          browserclaw /model set text <provider>",
            ])
        return "\n".join([
            "No image model available. Pick one or use the bundled fallback:",
            "  1) Gemini image:  export GEMINI_API_KEY=...",
            "  2) Ollama vision: ollama pull llava",
            "  3) Configure:     browserclaw /model set image <provider>",
            "  4) Fallback:      data/default_banner.png (text-only posts still work)",
        ])

    def _key(self, provider: Dict[str, Any]) -> str:
        env_name = str(provider.get("api_key_env", "") or "")
        return os.environ.get(env_name, "").strip() if env_name else ""

    def availability(self, provider_name: str) -> Dict[str, Any]:
        """Probe one provider. Returns availability without raising."""
        cfg = self.provider_config(provider_name)
        out: Dict[str, Any] = {
            "provider": provider_name, "available": False, "model": cfg.get("model", ""),
            "detail": "",
        }
        try:
            if provider_name in ("ollama", "ollama_vision"):
                base = str(cfg.get("base_url", "http://127.0.0.1:11434")).rstrip("/")
                tags = _get_json(f"{base}/api/tags", timeout=4.0, ollama=True)
                names = [str(m.get("name", "")) for m in tags.get("models", [])]
                model = str(cfg.get("model", ""))
                out["available"] = any(model in n or n.startswith(model.split(":")[0])
                                       for n in names) if model else bool(names)
                out["detail"] = "ollama models: " + ", ".join(names[:6]) if names \
                    else "no local models; run: ollama pull <model>"
            elif provider_name.startswith("gemini"):
                key = self._key(cfg)
                out["available"] = bool(key)
                out["detail"] = f"API key env: {cfg.get('api_key_env')}" if key \
                    else f"missing env: {cfg.get('api_key_env')}"
            elif provider_name in ("groq", "openai_compatible"):
                key = self._key(cfg)
                out["available"] = bool(key)
                out["detail"] = f"API key env: {cfg.get('api_key_env')}" if key \
                    else f"missing env: {cfg.get('api_key_env')}"
            else:
                out["detail"] = "unknown provider"
        except Exception as exc:
            out["detail"] = safe_detail(exc)
        return out

    def status(self) -> Dict[str, Any]:
        """Report text/image chains and which providers are ready."""
        result: Dict[str, Any] = {}
        for kind in ("text", "image"):
            chain = []
            for name in self.order(kind):
                entry = self.availability(name)
                entry["configured"] = name in (self.config.get("providers") or {})
                chain.append(entry)
            result[kind] = {
                "order": [e["provider"] for e in chain],
                "providers": chain,
                "ready": any(e["available"] for e in chain),
                "guidance": "" if any(e["available"] for e in chain)
                else self.guidance(kind),
            }
        return result

    # -- text ----------------------------------------------------------------

    def _call_ollama_text(self, cfg: Dict[str, Any], prompt: str,
                          system: Optional[str]) -> str:
        base = str(cfg.get("base_url", "http://127.0.0.1:11434")).rstrip("/")
        payload: Dict[str, Any] = {
            "model": cfg.get("model", "llama3.2"),
            "prompt": prompt,
            "stream": False,
        }
        if system:
            payload["system"] = system
        data = _post_json(f"{base}/api/generate", payload, timeout=60.0,
                          ollama=True)
        return str(data.get("response", "") or "").strip()

    def _call_gemini_text(self, cfg: Dict[str, Any], prompt: str,
                          system: Optional[str]) -> str:
        key = self._key(cfg)
        if not key:
            raise RuntimeError(f"missing {cfg.get('api_key_env')}")
        model = str(cfg.get("model", "gemini-2.0-flash"))
        parts = ([{"text": system}] if system else []) + [{"text": prompt}]
        data = _post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            {"contents": [{"role": "user", "parts": parts}]},
            headers={"x-goog-api-key": key}, timeout=60.0,
        )
        candidates = data.get("candidates") or []
        for candidate in candidates:
            content = (candidate or {}).get("content") or {}
            text = "".join(str(p.get("text", "")) for p in content.get("parts", []))
            if text.strip():
                return text.strip()
        return ""

    def _call_chat_text(self, cfg: Dict[str, Any], prompt: str,
                        system: Optional[str], *, groq: bool = False) -> str:
        key = self._key(cfg)
        if not key:
            raise RuntimeError(f"missing {cfg.get('api_key_env')}")
        base = "https://api.groq.com/openai/v1" if groq else \
            str(cfg.get("base_url", "https://api.openai.com/v1")).rstrip("/")
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        data = _post_json(
            f"{base}/chat/completions",
            {"model": cfg.get("model", ""), "messages": messages, "temperature": 0.4},
            headers={"Authorization": f"Bearer {key}"}, timeout=60.0,
        )
        choices = data.get("choices") or []
        return str(((choices[0] or {}).get("message") or {}).get("content", "")).strip() \
            if choices else ""

    def complete_text(self, prompt: str, *, system: Optional[str] = None,
                      kind: str = "text") -> str:
        """Try every provider in order; return the first real completion."""
        errors: List[str] = []
        for name in self.order(kind):
            cfg = self.provider_config(name)
            if not cfg:
                continue
            try:
                if name == "ollama":
                    text = self._call_ollama_text(cfg, prompt, system)
                elif name == "gemini":
                    text = self._call_gemini_text(cfg, prompt, system)
                elif name == "groq":
                    text = self._call_chat_text(cfg, prompt, system, groq=True)
                elif name == "openai_compatible":
                    text = self._call_chat_text(cfg, prompt, system)
                elif name.startswith("ollama"):
                    text = self._call_ollama_text(cfg, prompt, system)
                else:
                    continue
                if text:
                    logger.info("Text generated by %s (%s)", name, cfg.get("model", ""))
                    return text
                errors.append(f"{name}: empty response")
            except Exception as exc:
                errors.append(f"{name}: {safe_detail(exc)}")
                logger.warning("Text provider %s failed: %s", name, safe_detail(exc))
        raise ModelNotConfigured(
            "No text model could complete the request. " + "; ".join(errors[-4:]),
            self.guidance("text"),
        )

    # -- image ---------------------------------------------------------------

    def _call_gemini_image(self, cfg: Dict[str, Any], prompt: str,
                           out_path: Path) -> Optional[Path]:
        key = self._key(cfg)
        if not key:
            raise RuntimeError(f"missing {cfg.get('api_key_env')}")
        model = str(cfg.get("model", "gemini-2.0-flash-preview-image-generation"))
        data = _post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
            },
            headers={"x-goog-api-key": key}, timeout=120.0,
        )
        for candidate in data.get("candidates") or []:
            for part in ((candidate or {}).get("content") or {}).get("parts", []):
                inline = part.get("inlineData") or part.get("inline_data") or {}
                encoded = inline.get("data", "")
                if not encoded:
                    continue
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(base64.b64decode(encoded))
                return out_path
        return None

    def _call_ollama_vision_image(self, cfg: Dict[str, Any], prompt: str,
                                  out_path: Path) -> Optional[Path]:
        # Ollama vision models describe/verify images; they do not paint new
        # artwork. A real image generator must be configured for fresh banners.
        logger.info("Ollama vision is a verifier, not an image generator; skipping")
        return None

    def generate_image(self, prompt: str, out_path: Path | str) -> Optional[Path]:
        """Generate an image, returning its path or None when unavailable."""
        target = Path(out_path)
        errors: List[str] = []
        for name in self.order("image"):
            cfg = self.provider_config(name)
            if not cfg:
                continue
            try:
                if name == "gemini_flash_image":
                    result = self._call_gemini_image(cfg, prompt, target)
                elif name == "ollama_vision":
                    result = self._call_ollama_vision_image(cfg, prompt, target)
                else:
                    continue
                if result and result.is_file():
                    logger.info("Image generated by %s -> %s", name, result)
                    return result
                errors.append(f"{name}: no image data")
            except Exception as exc:
                errors.append(f"{name}: {safe_detail(exc)}")
                logger.warning("Image provider %s failed: %s", name, safe_detail(exc))
        logger.warning("No image model produced artwork: %s", "; ".join(errors[-3:]))
        return None

    def fallback_image(self) -> Optional[Path]:
        declared = (self.config.get("image", {}) or {}).get("fallback_file", "")
        candidate = Path(declared) if declared else BASE / "data" / "default_banner.png"
        if not candidate.is_absolute():
            candidate = BASE / candidate
        return candidate if candidate.is_file() else None


def router() -> ModelRouter:
    """Factory used by CLI, skills and the daily-prep stage."""
    return ModelRouter()
