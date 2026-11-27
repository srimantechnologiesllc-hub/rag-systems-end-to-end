"""Brightline's policy handbook: the 14 snippets the course builds up, and lab 1's retrieve().

Lesson 3 starts with six snippets, lesson 8 adds two, lesson 10 adds six.
Later lessons import DOCS and retrieve() from here instead of rebuilding them.
"""
import numpy as np
from rag import embed

DOCS = [
    # lesson 3
    {"id": "travel-hotel", "text": "Hotels: up to $250 per night in Tier 1 cities (New York, San Francisco, Chicago, Boston) and $175 elsewhere. Stays above the limit need a director's written approval before booking."},
    {"id": "travel-meals", "text": "Meals on business travel are reimbursed up to $75 per day. Alcohol is not reimbursable. Submit receipts within 30 days."},
    {"id": "it-vpn", "text": "To reset your VPN token, open the Brightline Access app, choose Reset token and confirm with your badge PIN. Error VPN-0x80 means the token expired."},
    {"id": "hr-pto", "text": "Full-time employees accrue 1.5 days of paid time off per month. Up to 10 unused days carry over to the next year."},
    {"id": "hr-remote", "text": "Employees may work remotely up to 3 days a week with manager approval. Contractors follow the terms of their agency contract."},
    {"id": "sec-device", "text": "Report a lost or stolen laptop to the security desk within 1 hour. Do not try to recover data yourself."},
    # lesson 8
    {"id": "it-wifi", "text": "Wi-Fi error NET-0x80 means your network certificate expired. Reconnect to BL-Secure to renew it."},
    {"id": "it-printer", "text": "Printer error PRN-0x81 means the toner is low. Replace the cartridge from the supply room."},
    # lesson 10
    {"id": "travel-loyalty", "text": "Hotel loyalty points earned on business stays belong to the employee. Do not choose a hotel for its points."},
    {"id": "travel-booking", "text": "Book hotels and flights through the travel portal at least 7 days before the trip."},
    {"id": "travel-conf", "text": "Conference hotels booked through the event organiser are exempt from nightly limits."},
    {"id": "fin-approval", "text": "Expense reports above $1,000 need a director's approval in the finance system before payment."},
    {"id": "office-denver", "text": "The Denver office is open 7am to 7pm. Visitors sign in at reception on the ground floor."},
    {"id": "office-boston", "text": "The Boston office has 40 hot desks. Book a desk in the Brightline app before you arrive."},
]
vectors = embed([d["text"] for d in DOCS])


def reindex():
    """Re-embed DOCS after adding to it (lesson 17 does)."""
    global vectors
    vectors = embed([d["text"] for d in DOCS])


def retrieve(question, k=2):
    q = embed([question])[0]
    scores = vectors @ q            # cosine similarity, one score per snippet
    top = np.argsort(-scores)[:k]   # indexes of the k highest scores
    return [(DOCS[i], float(scores[i])) for i in top]
