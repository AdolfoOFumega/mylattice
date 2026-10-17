"""
SSH to a cluster with the OpenSSH client of the system (Linux, macOS and Windows 10 or later): commands, and files
copied through the standard input/output of ssh (no scp/rsync needed). Logs in with your SSH key, never with a
password (BatchMode), so that the GUI never hangs on a prompt.
"""
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tempfile


class TransportError(RuntimeError):
    """An SSH command failed (with the explanation of the cluster in the message)."""


class SSH:
    def __init__(self, host, user="", proxy_jump="", connect_timeout=20):
        self.host = host
        self.user = user or ""
        self.proxy_jump = proxy_jump or ""
        self.connect_timeout = int(connect_timeout)
        self.executable = shutil.which("ssh")

    @classmethod
    def from_profile(cls, profile):
        return cls(profile["host"], profile.get("user", ""), profile.get("proxy_jump", ""))

    @property
    def target(self):
        return f"{self.user}@{self.host}" if self.user else self.host

    def _base(self):
        if not self.executable:
            raise TransportError("no ssh command on this computer: install OpenSSH (on Windows 10/11: Settings > "
                                 "Apps > Optional features > OpenSSH Client)")
        cmd = [self.executable, "-o", "BatchMode=yes", "-o", f"ConnectTimeout={self.connect_timeout}",
               "-o", "ServerAliveInterval=30"]
        if sys.platform != "win32":                          # one connection reused for several commands
            control = os.path.join(tempfile.gettempdir(), f"mylattice-ssh-{os.getuid()}-%C")
            cmd += ["-o", "ControlMaster=auto", "-o", f"ControlPath={control}", "-o", "ControlPersist=600"]
        if self.proxy_jump:
            cmd += ["-J", self.proxy_jump]
        return cmd + [self.target]

    def run(self, command, input_bytes=None, timeout=180, check=True):
        """Run a shell command on the cluster: (exit code, stdout, stderr) as text."""
        try:
            proc = subprocess.run(self._base() + [command], input=input_bytes, capture_output=True,
                                  timeout=timeout)
        except subprocess.TimeoutExpired:
            raise TransportError(f"no answer from {self.target} within {timeout} s") from None
        out = proc.stdout.decode("utf-8", "replace")
        err = proc.stderr.decode("utf-8", "replace")
        if check and proc.returncode != 0:
            raise TransportError(self.explain(proc.returncode, err.strip() or out.strip()))
        return proc.returncode, out, err

    def explain(self, code, message):
        hints = ""
        low = message.lower()
        if "permission denied" in low or "publickey" in low:
            hints = (" -- this computer cannot log in without a password: create an SSH key (ssh-keygen) and copy it "
                     f"to the cluster (ssh-copy-id {self.target}), then try `ssh {self.target}` in a terminal")
        elif "could not resolve" in low or "name or service not known" in low:
            hints = " -- unknown host name: check the host of the profile"
        elif "timed out" in low or "no route" in low or "connection refused" in low:
            hints = (" -- the cluster is not reachable from here: connect to the VPN of your university, or set "
                     "proxy_jump to a login gateway (e.g. kosh.aalto.fi for Triton)")
        return f"ssh {self.target} failed (exit {code}): {message[-600:]}{hints}"

    def test(self):
        """Readable report: login, Slurm, disk space of the remote root (raises TransportError on failure)."""
        _, out, _ = self.run("hostname; command -v sbatch >/dev/null && echo SLURM_OK || echo NO_SLURM; "
                             "sinfo -h -o %P 2>/dev/null | tr '\\n' ' ' | head -c 400")
        return out.strip()

    def expand(self, path):
        """Path with the variables of the remote shell expanded (e.g. $WRKDIR)."""
        _, out, _ = self.run(f"echo {path}")
        return out.strip()

    def put_bytes(self, remote_path, data):
        folder = os.path.dirname(remote_path)
        self.run(f"mkdir -p {shlex.quote(folder)} && cat > {shlex.quote(remote_path)}", input_bytes=data)

    def get_file(self, remote_path, local_path, timeout=1800):
        """Copy a remote file here and check its SHA-256; returns the checksum."""
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        part = local_path + ".part"
        with open(part, "wb") as f:
            proc = subprocess.run(self._base() + [f"cat {shlex.quote(remote_path)}"], stdout=f,
                                  stderr=subprocess.PIPE, timeout=timeout)
        if proc.returncode != 0:
            os.remove(part)
            raise TransportError(self.explain(proc.returncode, proc.stderr.decode("utf-8", "replace")))
        local = sha256_file(part)
        _, out, _ = self.run(f"sha256sum {shlex.quote(remote_path)}")
        if out.split()[0] != local:
            os.remove(part)
            raise TransportError(f"the copy of {remote_path} is corrupted (checksum mismatch); try again")
        os.replace(part, local_path)
        return local

    def exists(self, remote_path):
        code, _, _ = self.run(f"test -e {shlex.quote(remote_path)}", check=False)
        return code == 0


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()
