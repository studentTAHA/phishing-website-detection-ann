"""STEP 1: Feature engineering - URL ko numbers mein badalna.
Sirf HOSTNAME use hota hai (scheme, www, path ignore) kyunki PhiUSIIL ki saari
legitimate URLs https://www.site.com format mein hain. Poori URL dete to model
"path hai = phishing" jaisa shortcut seekh leta."""
import math
import re
from collections import Counter
from urllib.parse import urlsplit

KEYWORDS = ["login", "signin", "verify", "secure", "account", "update", "confirm",
            "bank", "wallet", "password", "support", "billing", "free", "bonus",
            "gift", "claim", "unlock", "auth", "webscr", "recover"]

BRANDS = ["paypal", "google", "facebook", "apple", "amazon", "microsoft", "netflix",
          "instagram", "whatsapp", "metamask", "outlook", "office", "coinbase",
          "binance", "dhl", "usps", "chase", "yahoo", "linkedin", "telegram"]

FREE_HOSTS = ["firebaseapp.com", "web.app", "godaddysites.com", "weebly.com", "wixsite.com",
              "blogspot.com", "github.io", "netlify.app", "vercel.app", "pages.dev",
              "workers.dev", "r2.dev", "ipfs.io", "cloudflare-ipfs.com", "000webhostapp.com",
              "repl.co", "glitch.me", "weeblysite.com", "webflow.io", "herokuapp.com"]

SHORTENERS = ["bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly", "rb.gy", "ow.ly", "qrco.de"]


def get_host(url: str) -> str:
    url = str(url).strip().lower()
    if "://" not in url:
        url = "http://" + url
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        host = ""
    host = host.rstrip(".")
    return host[4:] if host.startswith("www.") else host


def entropy(text: str) -> float:
    """Randomness: 'x7kq9z' ki entropy 'google' se zyada hoti hai."""
    if not text:
        return 0.0
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in Counter(text).values())


def extract_features(url: str) -> dict:
    host = get_host(url)
    labels = host.split(".") if host else [""]
    tld = labels[-1]
    is_ip = bool(re.fullmatch(r"(\d{1,3}\.){3}\d{1,3}", host))
    n = max(len(host), 1)
    letters = [c for c in host if c.isalpha()]
    digits = sum(c.isdigit() for c in host)
    free = next((h for h in FREE_HOSTS if host == h or host.endswith("." + h)), None)
    fake_brand = any(b in host and b not in (labels[-2:-1] or [""]) for b in BRANDS)
    return {
        "host_length": len(host),
        "num_dots": host.count("."),
        "num_hyphens": host.count("-"),
        "num_digits": digits,
        "digit_ratio": digits / n,
        "is_ip_address": int(is_ip),
        "tld_length": len(tld),
        "longest_label": max(len(x) for x in labels),
        "first_label_length": len(labels[0]),
        "host_entropy": entropy(host),
        "first_label_entropy": entropy(labels[0]),
        "vowel_ratio": sum(c in "aeiou" for c in letters) / max(len(letters), 1),
        "max_consonant_run": max((len(x) for x in re.findall(r"[b-df-hj-np-tv-z]+", host)), default=0),
        "suspicious_words": sum(k in host for k in KEYWORDS),
        "fake_brand": int(fake_brand),
        "free_hosting": int(free is not None),
        "url_shortener": int(host in SHORTENERS),
        "punycode": int("xn--" in host),
        "common_tld": int(tld in {"com", "org", "net", "edu", "gov", "pk", "uk", "de"}),
    }


FEATURE_NAMES = list(extract_features("example.com").keys())
