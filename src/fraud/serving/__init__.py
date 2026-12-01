"""Serving logic shared by the API: request -> features -> score -> decision + reasons.

Kept free of web-framework code so it can be tested (and reused for batch scoring)
without starting a server.
"""
