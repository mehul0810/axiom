"""Frozen Nano 1.2 evaluation. Pairs are adjacent in packet order.

The prompts and answers were written for this evaluation. The 16 Python
helpers shown in the function questions come from the local CPython 3.9.6
standard library (Lib, Xcode build). Source was parsed statically. Function
names were replaced, docstrings and comments omitted and formatting normalized
with ast.unparse. The other code examples are original. Never execute prompts.

Source helpers by pair, in order of appearance:
    calendar: _prevmonth, _nextmonth
    statistics: median_high, median_low
    operator: countOf, indexOf
    ntpath: dirname, basename
    re: fullmatch, match
    urllib.parse: _splitquery, _splittag
    http.cookiejar: strip_quotes and string: capwords
    bisect: insort_right, insort_left

CPython notices for these excerpts appear at the end of this file.
"""

from hashlib import sha256
import json
from pathlib import Path

from evals.public_transfer import grade as grade

PACKET = Path(__file__).with_name("blind12.json")
SHA256 = "d6a64db055235986e1f885705ae9c924ab5a639f9dcb30b9fcf12c1eb70eacaf"
SUITES = (
    "blind12-copy", "blind12-extract", "blind12-function", "blind12-json",
    "blind12-tools", "blind12-math", "blind12-reason", "blind12-code",
)


def cases():
    """Read a fresh copy of the pinned rows, preserving their pairing."""
    data = PACKET.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Nano 1.2 blind packet hash mismatch")
    return json.loads(data)


# CPython re module: Copyright (c) 1998-2001 by Secret Labs AB. All rights reserved.
# Copyright (c) 1995-2001 Corporation for National Research Initiatives; All Rights
# Reserved.
#
# Python 1.6.1 is made available subject to the terms and
# conditions in CNRI's License Agreement.  This Agreement together with
# Python 1.6.1 may be located on the Internet using the following
# unique, persistent identifier (known as a handle): 1895.22/1013.  This
# Agreement may also be obtained from a proxy server on the Internet
# using the following URL: http://hdl.handle.net/1895.22/1013
#
# PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2
# --------------------------------------------
#
# 1. This LICENSE AGREEMENT is between the Python Software Foundation
# ("PSF"), and the Individual or Organization ("Licensee") accessing and
# otherwise using this software ("Python") in source or binary form and
# its associated documentation.
#
# 2. Subject to the terms and conditions of this License Agreement, PSF hereby
# grants Licensee a nonexclusive, royalty-free, world-wide license to reproduce,
# analyze, test, perform and/or display publicly, prepare derivative works,
# distribute, and otherwise use Python alone or in any derivative version,
# provided, however, that PSF's License Agreement and PSF's notice of copyright,
# i.e., "Copyright (c) 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010,
# 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021 Python Software Foundation;
# All Rights Reserved" are retained in Python alone or in any derivative version
# prepared by Licensee.
#
# 3. In the event Licensee prepares a derivative work that is based on
# or incorporates Python or any part thereof, and wants to make
# the derivative work available to others as provided herein, then
# Licensee hereby agrees to include in any such work a brief summary of
# the changes made to Python.
#
# 4. PSF is making Python available to Licensee on an "AS IS"
# basis.  PSF MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR
# IMPLIED.  BY WAY OF EXAMPLE, BUT NOT LIMITATION, PSF MAKES NO AND
# DISCLAIMS ANY REPRESENTATION OR WARRANTY OF MERCHANTABILITY OR FITNESS
# FOR ANY PARTICULAR PURPOSE OR THAT THE USE OF PYTHON WILL NOT
# INFRINGE ANY THIRD PARTY RIGHTS.
#
# 5. PSF SHALL NOT BE LIABLE TO LICENSEE OR ANY OTHER USERS OF PYTHON
# FOR ANY INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES OR LOSS AS
# A RESULT OF MODIFYING, DISTRIBUTING, OR OTHERWISE USING PYTHON,
# OR ANY DERIVATIVE THEREOF, EVEN IF ADVISED OF THE POSSIBILITY THEREOF.
#
# 6. This License Agreement will automatically terminate upon a material
# breach of its terms and conditions.
#
# 7. Nothing in this License Agreement shall be deemed to create any
# relationship of agency, partnership, or joint venture between PSF and
# Licensee.  This License Agreement does not grant permission to use PSF
# trademarks or trade name in a trademark sense to endorse or promote
# products or services of Licensee, or any third party.
#
# 8. By copying, installing or otherwise using Python, Licensee
# agrees to be bound by the terms and conditions of this License
# Agreement.
