"""Stage 2: live register-cycles of a layer and the outcome of every single-bit upset.

``acepop`` draws the live register-cycles of a layer and evaluates each bit of
the struck register on the INT8 chain that ``graph`` builds from the float twin
(``fullpop``, ``events``, ``fault_line``, ``sasim``). ``rtlsfi`` and
``board_chain`` run the same chain for the RTL and board campaigns, and
``poolrail`` measures the input range of every average pooling.
"""
