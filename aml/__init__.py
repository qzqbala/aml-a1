"""NumPy deep-learning library for AML take-home assignment 1."""

# Variant: last four digits of the student ID (check this!)
STUDENT_ID_LAST4 = "2806"
a, b, c, d = (int(ch) for ch in STUDENT_ID_LAST4)
SEED = int(STUDENT_ID_LAST4)   # s
H = 100 + 10 * d               # hidden size
