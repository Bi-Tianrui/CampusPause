"""Fixed-origin requests with system CA verification and no redirects."""

import os
from pathlib import Path
import ssl
import sys
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def tls_context():
    ctx = ssl.create_default_context()
    if (
        sys.platform == "darwin"
        and not os.environ.get("SSL_CERT_FILE")
        and not os.environ.get("SSL_CERT_DIR")
        and not ctx.cert_store_stats()["x509_ca"]
        and Path("/etc/ssl/cert.pem").is_file()
    ):
        ctx.load_verify_locations(cafile="/etc/ssl/cert.pem")
    return ctx


def https(request, timeout):
    secure = urllib.request.HTTPSHandler(context=tls_context())
    return urllib.request.build_opener(NoRedirect, secure).open(request, timeout=timeout)
