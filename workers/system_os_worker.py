"""System / OS worker — subprocess and file ops, stdlib only."""

import os
import shutil
import subprocess
import sys
import shlex
from typing import Any, Dict, List, Optional


class SystemOSWorker:
    """Lightweight OS interaction using only Python stdlib."""

    def __init__(self, allowed_roots: Optional[List[str]] = None):
        self.allowed_roots = [os.path.abspath(r) for r in (allowed_roots or [])]

    # ------------------------------------------------------------------
    # Command execution
    # ------------------------------------------------------------------

    def run_cmd(
        self,
        cmd: str,
        shell: bool = False,
        timeout_sec: float = 30.0,
        cwd: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            commands = [part.strip() for part in cmd.split("&&")] if isinstance(cmd, str) else [cmd]
            output = []
            errors = []
            returncode = 0
            for command in commands:
                if any(char in command for char in "&|<>`"):
                    return {"ok": False, "returncode": -1,
                            "stderr": "Command contains disallowed shell metacharacters"}
                argv = command if isinstance(command, list) else shlex.split(command, posix=False)
                if not argv or argv[0].strip('"') not in {"echo", "ver", "uname", "tasklist", "pgrep", "taskkill"}:
                    return {"ok": False, "returncode": -1,
                            "stderr": f"Command not allowed: {argv[0] if argv else command}"}
                if sys.platform == "win32" and argv[0].strip('"') in {"echo", "ver"}:
                    argv = ["cmd.exe", "/d", "/c", command]
                proc = subprocess.run(argv, shell=False, timeout=timeout_sec, cwd=cwd,
                                      capture_output=True, text=True)
                output.append(proc.stdout)
                errors.append(proc.stderr)
                returncode = proc.returncode
                if returncode != 0:
                    break
            return {
                "ok": returncode == 0,
                "returncode": returncode,
                "stdout": "".join(output),
                "stderr": "".join(errors),
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "returncode": -1, "stderr": "TimeoutExpired"}
        except OSError as exc:
            return {"ok": False, "returncode": -1, "stderr": str(exc)}

    def run_powershell(
        self, script: str, timeout_sec: float = 30.0
    ) -> Dict[str, Any]:
        cmd = ["powershell", "-NonInteractive", "-NoProfile", "-Command", script]
        try:
            proc = subprocess.run(
                cmd,
                timeout=timeout_sec,
                capture_output=True,
                text=True,
            )
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "returncode": -1, "stderr": "TimeoutExpired"}
        except OSError as exc:
            return {"ok": False, "returncode": -1, "stderr": str(exc)}

    def tail_log(
        self, path: str, lines: int = 50
    ) -> Dict[str, Any]:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                all_lines = f.readlines()
            return {
                "ok": True,
                "lines": all_lines[-lines:],
            }
        except FileNotFoundError:
            return {"ok": False, "lines": []}
        except OSError as exc:
            return {"ok": False, "lines": [], "error": str(exc)}

    # ------------------------------------------------------------------
    # Process management
    # ------------------------------------------------------------------

    def is_process_running(self, name: str) -> Dict[str, Any]:
        try:
            if sys.platform == "win32":
                cmd = f'tasklist /FI "IMAGENAME eq {name}" /FO CSV /NH'
                result = self.run_cmd(cmd)
                return {"ok": result["ok"], "running": name.lower() in result["stdout"].lower()}
            else:
                cmd = f"pgrep -f '{name}'"
                result = self.run_cmd(cmd, shell=True)
                return {"ok": result["ok"], "running": bool(result["stdout"].strip())}
        except Exception as exc:
            return {"ok": False, "running": False, "error": str(exc)}

    def kill_process(self, name: str) -> Dict[str, Any]:
        try:
            if sys.platform == "win32":
                cmd = f'taskkill /F /IM {name}'
            else:
                cmd = f"pkill -f '{name}'"
            result = self.run_cmd(cmd)
            return {"ok": result["ok"], "returncode": result.get("returncode")}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # ------------------------------------------------------------------
    # File operations
    # ------------------------------------------------------------------

    def _check_root(self, path: str) -> bool:
        if not self.allowed_roots:
            return True
        abspath = os.path.abspath(path)
        return any(abspath.startswith(root) for root in self.allowed_roots)

    def list_dir(self, path: str) -> Dict[str, Any]:
        if not self._check_root(path):
            return {"ok": False, "error": "PermissionError: path outside allowed roots"}
        try:
            entries = os.listdir(path)
            return {"ok": True, "entries": entries}
        except FileNotFoundError:
            return {"ok": False, "entries": [], "error": "FileNotFoundError"}
        except OSError as exc:
            return {"ok": False, "entries": [], "error": str(exc)}

    def read_file(self, path: str, max_chars: int = 12000) -> Dict[str, Any]:
        if not self._check_root(path):
            return {"ok": False, "error": "PermissionError: path outside allowed roots"}
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(max_chars)
            return {"ok": True, "content": content, "chars_read": len(content)}
        except FileNotFoundError:
            return {"ok": False, "content": "", "error": "FileNotFoundError"}
        except OSError as exc:
            return {"ok": False, "content": "", "error": str(exc)}

    def write_file(self, path: str, content: str) -> Dict[str, Any]:
        if not self._check_root(path):
            return {"ok": False, "error": "PermissionError: path outside allowed roots"}
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return {"ok": True, "bytes_written": len(content.encode("utf-8"))}
        except OSError as exc:
            return {"ok": False, "error": str(exc)}

    def copy_file(self, src: str, dst: str) -> Dict[str, Any]:
        if not self._check_root(src) or not self._check_root(dst):
            return {"ok": False, "error": "PermissionError: path outside allowed roots"}
        try:
            shutil.copy2(src, dst)
            return {"ok": True}
        except OSError as exc:
            return {"ok": False, "error": str(exc)}

    def move_file(self, src: str, dst: str) -> Dict[str, Any]:
        if not self._check_root(src) or not self._check_root(dst):
            return {"ok": False, "error": "PermissionError: path outside allowed roots"}
        try:
            shutil.move(src, dst)
            return {"ok": True}
        except OSError as exc:
            return {"ok": False, "error": str(exc)}

    def delete_path(self, path: str) -> Dict[str, Any]:
        if not self._check_root(path):
            return {"ok": False, "error": "PermissionError: path outside allowed roots"}
        try:
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
            return {"ok": True}
        except FileNotFoundError:
            return {"ok": False, "error": "FileNotFoundError"}
        except OSError as exc:
            return {"ok": False, "error": str(exc)}
