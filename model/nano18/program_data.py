"""Original supervised Python curriculum. No external questions or code.

Each group defines shared argument tuples. The ensuing rows contain a grammar
symbol, independently authored results, three training descriptions and one
reserved description. All results are checked before any fitting takes place.
"""
from __future__ import annotations

import ast
import json
import math
import random
from collections import Counter
from pathlib import Path

from . import programs


def lessons():
    def group(inputs, rows):
        for key, outputs, train_a, train_b, train_c, dev in rows:
            yield key, inputs, outputs, (train_a, train_b, train_c), dev

    yield from group([(6, 2), (3, 4), (0, 5)], [
        ('add', [8, 7, 5], 'add two numbers', 'return the sum of both values', 'total two operands with plus', 'compute the total of a pair of integers'),
        ('subtract', [4, -1, -5], 'subtract the second number from the first', 'compute the signed difference of two numbers', 'do the first operand minus the other', 'give the first value minus the next'),
        ('multiply', [12, 12, 0], 'multiply two numbers', 'find the product of two values', 'calculate rectangle area by multiplying length and width', 'calculate the area of a rectangle using length and width'),
        ('divide', [3., .75, 0.], 'divide the first number by the second', 'return the ratio of two numbers', 'evaluate floating point division', 'give the true division result'),
        ('quotient', [3, 0, 0], 'perform floor division', 'get the integer quotient', 'give the floor of the division result', 'divide with rounding down to an integer'),
        ('remainder', [0, 3, 0], 'compute a modulo b', 'find the remainder after integer division', 'apply the modulus operator', 'implement the modulus operation'),
        ('power', [36, 81, 0], 'raise the base to a power', 'perform exponentiation with two numbers', 'take a numeric base and an exponent', 'compute a raised to the exponent b'),
        ('distance', [4, 1, 5], 'return the absolute difference', 'find the distance between two numbers', 'measure the gap between the values ignoring the sign', 'get the unsigned difference of the pair'),
        ('larger', [6, 4, 5], 'find the maximum of two numbers', 'pick the larger value', 'select whichever of two integers is greater', 'return the greater of the pair'),
        ('smaller', [2, 3, 0], 'find the minimum of two numbers', 'pick the smaller value', 'choose whichever of two numbers is lesser', 'return the lesser of the pair'),
        ('average_pair', [4., 3.5, 2.5], 'average two numbers', 'return the arithmetic mean of two values', 'get the midpoint between endpoints', 'calculate the midpoint of a pair'),
        ('gcd', [2, 1, 5], 'calculate the greatest common divisor', 'get the gcd of two integers', 'compute the greatest common factor', 'find the highest common factor'),
        ('lcm', [6, 12, 0], 'calculate the least common multiple', 'get the lcm of the numbers', 'find the lowest common multiple of both inputs', 'find their smallest common multiple'),
        ('divisible', [True, False, True], 'test if a is divisible by b', 'check whether the second integer divides the first', 'check whether a is an exact multiple of b', 'is the first a multiple of the second'),
        ('hypotenuse', [6.324555320336759, 5., 5.], 'calculate the hypotenuse', 'find the length of the longest side of a right triangle given the legs', 'use the Pythagorean theorem on side lengths', 'return the Euclidean norm of two coordinates'),
        ('rectangle_perimeter', [16, 14, 10], 'calculate the perimeter of a rectangle', 'return the rectangle perimeter given length and width', 'get the total distance around a rectangle', 'find the full boundary length of the rectangular shape'),
        ('triangle_area', [6., 6., 0.], 'compute the area of a triangle', 'use base and height to calculate triangle area', 'determine triangular area using height and base', 'how much area does this triangle cover'),
        ('swap', [(2, 6), (4, 3), (5, 0)], 'swap two values as a tuple', 'exchange both arguments and return a pair', 'output both values in reversed order', 'return the pair in reverse order'),
    ])
    yield from group([(-3,), (0,), (8,)], [
        ('double', [-6, 0, 16], 'double the number', 'multiply the input by two', 'scale by 2 to obtain twice as much', 'give twice the supplied value'),
        ('triple', [-9, 0, 24], 'triple the number', 'multiply a number by three', 'multiply the value by 3', 'give three times the value'),
        ('half', [-1.5, 0., 4.], 'halve the number', 'divide the value by two', 'divide by 2 for half', 'calculate one half of the input'),
        ('increment', [-2, 1, 9], 'add one to the number', 'increment an integer by 1', 'get the successor of the integer', 'give the next consecutive integer'),
        ('decrement', [-4, -1, 7], 'subtract one from the number', 'decrement a value by 1', 'get the predecessor of the integer', 'give the previous integer'),
        ('negate', [3, 0, -8], 'negate the value', 'reverse the sign of the number', 'return the opposite additive value', 'return its additive inverse'),
        ('absolute', [3, 0, 8], 'get the absolute value', 'return the magnitude of a signed number', 'ignore the sign using abs', 'compute the absolute of an integer'),
        ('square', [9, 0, 64], 'square a number', 'raise the number to the second power', 'multiply the number by itself to get its square', 'return the input squared'),
        ('cube', [-27, 0, 512], 'cube a number', 'raise the number to the third power', 'get the cubed value using exponent 3', 'return the input cubed'),
        ('even', [False, True, True], 'check if the number is even', 'test divisibility by two', 'is this an even number', 'is the supplied integer even'),
        ('odd', [True, False, False], 'check if the number is odd', 'test for an odd integer', 'is this an odd number', 'tell me whether it has odd parity as an integer'),
        ('positive', [False, False, True], 'check if a number is positive', 'test if the input is greater than zero', 'is the number above zero', 'is the given value strictly positive'),
        ('negative', [True, False, False], 'check if a number is negative', 'test if the value is less than zero', 'is this integer below 0', 'does the value fall below zero'),
        ('sign', [-1, 0, 1], 'return the sign of a number', 'implement the signum function', 'return 1 for positive or -1 for negative otherwise 0', 'map by sign to -1, 0 or 1'),
        ('stringify', ['-3', '0', '8'], 'convert the number to a string', 'turn an integer into text', 'cast an int to str', 'return its decimal string representation'),
    ])
    yield from group([(1900,), (2000,), (2025,), (2028,)], [
        ('leap_year', [False, True, False, True], 'check if a year is a leap year', 'test for a Gregorian leap year', 'check the leap year rule for a calendar year', 'decide whether February has a leap day that year'),
    ])
    yield from group([(0,), (4,), (7,)], [
        ('factorial', [1, 24, 5040], 'calculate the factorial of n', 'multiply the integers from 1 through n', 'compute n factorial for a nonnegative integer', 'return the nth factorial'),
        ('triangular', [0, 10, 28], 'sum the first n natural numbers', 'compute the nth triangular number', 'add up consecutive numbers between one and n inclusive', 'add the integers from 1 up to and including n'),
        ('sum_squares', [0, 30, 140], 'sum squares from 1 to n', 'total the squares of the first n natural numbers', 'sum each squared value in the first n counting numbers', 'add every squared integer up to n inclusive'),
        ('prime', [False, False, True], 'check whether n is prime', 'test a number for primality', 'is the positive integer a prime', 'determine if this integer is a prime number'),
        ('perfect_square', [True, True, False], 'check for a perfect square', 'test whether n is the square of an integer', 'decide if this number is a perfect square', 'decide if the square root is integral'),
        ('root', [0., 2., 2.6457513110645907], 'calculate the square root', 'compute the nonnegative sqrt of a number', 'return sqrt for a nonnegative integer', 'give the principal square root of this number'),
        ('set_bits', [0, 1, 3], 'count set bits', 'calculate the number of ones in binary', 'count the 1 bits in the binary expansion', 'return the population count for these bits'),
        ('power_of_two', [False, True, False], 'check for a power of two', 'test whether the integer is a power of 2', 'test if the number equals two raised to a nonnegative integer', 'is this a positive integer power of two'),
        ('circle_area', [0., 50.26548245743669, 153.93804002589985], 'compute circle area', 'find the area of a circle from its radius', 'find disk area from a radius', 'use the radius to calculate the disk area'),
        ('circumference', [0., 25.132741228718345, 43.982297150257104], 'calculate the circumference of a circle', 'use the radius for the perimeter of a circle', 'get the length around a circle using its radius', 'get the circular circumference from radius'),
    ])
    yield from group([(1,), (6,), (11,)], [
        ('divisors', [[1], [1, 2, 3, 6], [1, 11]], 'list all positive divisors', 'find the factors of a positive integer in order', 'compute an ascending list of factors', 'return the sorted list of integer divisors'),
    ])
    yield from group([(0,), (120,), (171,)], [
        ('digit_sum', [0, 3, 9], 'sum the digits of an integer', 'add all decimal digits of the number', 'total the digits in the base ten expansion', 'find the total of its individual digits'),
        ('digit_count', [1, 3, 3], 'count the digits in a number', 'get the number of decimal digits in an integer', 'measure integer length in digits', 'how many digits does the integer have'),
        ('reverse_number', [0, 21, 171], 'reverse an integer', 'reverse the digits of a number as an integer', 'convert the reversed decimal digits back into a number', 'read the number backwards and return an int'),
        ('number_palindrome', [True, False, True], 'check whether the number is a palindrome', 'test for a palindromic integer', 'test whether an integer reads the same backwards', 'are the digits of this integer a palindrome'),
        ('binary', ['0', '1111000', '10101011'], 'convert decimal to binary string without prefix', 'get the base 2 representation of a number', 'output the base two notation of the given integer', 'format the integer in binary without 0b'),
        ('octal', ['0', '170', '253'], 'convert decimal to octal string without prefix', 'get the base 8 representation of a number', 'produce octal digits of an integer', 'format the integer in octal without 0o'),
        ('hexadecimal', ['0', '78', 'ab'], 'convert decimal to lowercase hexadecimal without prefix', 'get the base 16 string for an integer', 'return a lower case hex numeral', 'format the number in lower case hex without 0x'),
    ])
    yield from group([(0,), (32,), (180,)], [
        ('fahrenheit', [32., 89.6, 356.], 'convert Celsius to Fahrenheit', 'change the temperature from C to F', 'express a Celsius reading in degrees Fahrenheit', 'give Fahrenheit for the supplied degrees Celsius'),
        ('celsius', [-17.77777777777778, 0., 82.22222222222223], 'convert Fahrenheit to Celsius', 'change the temperature from F to C', 'express a Fahrenheit reading in degrees Celsius', 'give Celsius for the supplied degrees Fahrenheit'),
        ('radians', [0., 0.5585053606381855, 3.141592653589793], 'convert degrees to radians', 'turn a degree measurement into radians', 'output radians for an angle provided in degrees', 'express this angle in radians given degrees'),
        ('degrees', [0., 1833.4649444186343, 10313.240312354817], 'convert radians to degrees', 'turn a radian angle into degrees', 'output degrees for an angle provided in radians', 'express this angle in degrees given radians'),
    ])
    yield from group([('0',), ('11',), ('101',)], [
        ('from_binary', [0, 3, 5], 'convert a binary string to decimal', 'parse base 2 digits as an integer', 'turn binary text into a number', 'decode the binary text into an int'),
        ('from_hex', [0, 17, 257], 'convert a hexadecimal string to decimal', 'parse a base 16 string as an integer', 'turn a hex numeral into a number', 'decode hex text to an int'),
        ('parse_int', [0, 11, 101], 'convert a decimal string to an integer', 'parse a base ten number from text', 'read a decimal integer from a string', 'read a string as an int'),
    ])
    yield from group([('',), ('AbA',), (' hi  Jo9 ',)], [
        ('reverse', ['', 'AbA', ' 9oJ  ih '], 'reverse a string', 'return the sequence backwards', 'reverse all characters in the text', 'put all characters in reverse order'),
        ('length', [0, 3, 9], 'return the length of a string', 'count all characters in the sequence', 'get the number of characters of a string', 'how many characters does the text contain'),
        ('palindrome', [True, True, False], 'check if the string is a palindrome', 'test whether the text reads the same backwards', 'is the supplied string palindromic', 'is this text palindromic'),
        ('upper', ['', 'ABA', ' HI  JO9 '], 'convert a string to uppercase', 'make every letter upper case', 'transform text into all capitals', 'turn the text into capital letters'),
        ('lower', ['', 'aba', ' hi  jo9 '], 'convert a string to lowercase', 'make every letter lower case', 'change the letters to small letters', 'use only lowercase for the text'),
        ('title', ['', 'Aba', ' Hi  Jo9 '], 'convert a string to title case', 'capitalize each word in the string', 'title case every word', 'put the sentence in title case'),
        ('capitalize', ['', 'Aba', ' hi  jo9 '], 'capitalize the first character and lowercase the rest', 'apply string capitalization to the whole text', 'capitalize just the start of the string', 'uppercase only the initial character and lower the others'),
        ('swap_case', ['', 'aBa', ' HI  jO9 '], 'swap the case of each letter', 'invert upper and lower case in a string', 'toggle case for all letters', 'toggle letter case across the text'),
        ('trim', ['', 'AbA', 'hi  Jo9'], 'trim a string', 'strip leading and trailing whitespace', 'remove extra spaces around the input', 'remove whitespace at both ends'),
        ('collapse_spaces', ['', 'AbA', 'hi Jo9'], 'collapse whitespace between words and trim', 'normalize spaces using one space between words', 'replace multiple spaces between words with a single space', 'strip the text and replace runs of whitespace with one space'),
        ('split_words', [[], ['AbA'], ['hi', 'Jo9']], 'split text into words', 'return a list of whitespace separated words', 'tokenize text into a word list', 'tokenize the sentence at whitespace'),
        ('word_count', [0, 1, 2], 'count words in a string', 'get the number of words in a sentence', 'tell how many words are in the text', 'how many words appear in this text'),
        ('reverse_words', ['', 'AbA', 'Jo9 hi'], 'reverse word order in a sentence', 'return the words backwards separated by spaces', 'reverse a sentence word by word with spaces', 'reorder words in reverse without changing their letters'),
        ('longest_word', ['', 'AbA', 'Jo9'], 'find the longest word in a sentence', 'return the word with the most characters', 'select the word of greatest length', 'pick the first word of maximum length'),
        ('shortest_word', ['', 'AbA', 'hi'], 'find the shortest word in a sentence', 'return the word with the fewest characters', 'select the word of least length', 'pick the first word of minimum length'),
        ('initials', ['', 'A', 'hJ'], 'extract the initials', 'join the first letter of every word', 'construct initials from a name', 'form a string from word initials preserving case'),
        ('vowels', [0, 2, 2], 'count vowels in a string', 'find the number of vowel letters ignoring case', 'how many vowel characters are in this string', 'how many vowels does the text have'),
        ('consonants', [0, 1, 2], 'count consonants in a string', 'find the number of consonant letters ignoring case', 'how many consonants are in this sentence', 'how many consonants does the text have'),
        ('no_vowels', ['', 'b', ' h  J9 '], 'remove vowels from a string', 'delete every vowel letter ignoring case', 'filter out vowels from text', 'strip all the vowels out of this text'),
        ('digit_chars', ['', '', '9'], 'extract digits as a string', 'keep only digit characters', 'extract only the digits from mixed text', 'join all digits found in the text'),
        ('no_digits', ['', 'AbA', ' hi  Jo '], 'remove digits from a string', 'delete all numeric digits in text', 'take out every digit in a string', 'strip the digits out of this sentence'),
        ('count_digits', [0, 0, 1], 'count digits in a string', 'find the number of digit characters', 'how many numeric characters are in the text', 'how many digits appear within the text'),
        ('count_letters', [0, 3, 4], 'count letters in a string', 'find the number of alphabetic characters', 'how many alphabetic letters are in the sentence', 'how many letters appear within the text'),
        ('count_upper', [0, 2, 1], 'count uppercase letters', 'get the number of upper case characters', 'how many capital letters appear here', 'how many capitals are in the string'),
        ('count_lower', [0, 1, 3], 'count lowercase letters', 'get the number of lower case characters', 'how many lower case letters occur here', 'how many lowercase characters are in the text'),
        ('letters_only', [False, True, False], 'check if a string contains only letters', 'test whether the text is alphabetic', 'does the entire string consist of letters', 'are all the characters alphabetic letters'),
        ('distinct_chars', ['', 'Ab', ' hiJo9'], 'remove duplicate characters in order', 'keep the first occurrence of each distinct character as a string', 'deduplicate string characters keeping their first appearances', 'deduplicate the letters without reordering the text'),
        ('sorted_chars', ['', 'AAb', '    9Jhio'], 'sort characters in a string', 'order all characters by code point and join them', 'arrange letters in sorted order', 'return a string with its letters sorted'),
    ])
    yield from group([('7',), ('hi  Jo\t5',), ('',)], [
        ('digits_only', [True, False, False], 'check for a string of only digits', 'test whether every character is a digit', 'is the entire string numeric digits', 'does the text consist entirely of digits'),
        ('no_whitespace', ['7', 'hiJo5', ''], 'remove all whitespace', 'strip spaces tabs and newlines from a string', 'remove whitespace everywhere in the text', 'delete all whitespace characters in the text'),
        ('no_spaces', ['7', 'hiJo\t5', ''], 'remove all spaces from a string', 'delete literal space characters only', 'eliminate spaces but retain other whitespace', 'strip every space while preserving tabs'),
    ])
    yield from group([('aba', 'a'), ('ab', 'ba'), ('tape', 'pe')], [
        ('anagram', [False, True, False], 'check if two strings are anagrams', 'test for an anagram with matching character counts', 'are the two words anagrams of one another', 'are the letters rearranged into an anagram'),
        ('starts', [True, False, False], 'check if a string starts with a prefix', 'test for the specified prefix', 'does the string begin with this prefix', 'does this text begin with the second string'),
        ('ends', [True, False, True], 'check if a string ends with a suffix', 'test for the specified suffix', 'does the text end with this suffix', 'does this text finish with the second string'),
        ('contains', [True, False, True], 'check if a string contains a substring', 'test membership of a substring in the text', 'check if the second string occurs within the first', 'is the second string found in the first'),
        ('occurrences', [2, 0, 1], 'count occurrences of a substring', 'find the frequency of the given character in text', 'count nonoverlapping matches of a substring', 'how many times does the second string occur in the first'),
        ('first_match', [0, -1, 2], 'find the index of a substring or -1', 'return the first position of the given text or minus one', 'get the starting index of the match or return -1', 'locate the first substring match and give -1 if missing'),
        ('remove', ['b', 'ab', 'ta'], 'remove all occurrences of a substring', 'delete the given character from a string', 'erase a substring everywhere it occurs', 'erase every match of this substring'),
    ])
    yield from group([('ab', 'b', 'c'), ('abab', 'ab', 'Q'), ('', 'abc', '3')], [
        ('replace', ['ac', 'QQ', ''], 'replace all occurrences of one string with another', 'substitute a new substring for the old one', 'replace a substring with the new text', 'replace every matching part in the text'),
    ])
    yield from group([([4, -1, 4, 0],), ([1, 2, 3],), ([-4, -3],)], [
        ('sum_list', [7, 6, -7], 'sum the numbers in a list', 'add all elements of the array', 'calculate the total of a sequence of numbers', 'compute the total across these list items'),
        ('product', [0, 6, 12], 'multiply all elements of a list', 'get the product of numbers in an array', 'multiply the sequence together', 'return the list product'),
        ('mean', [1.75, 2, -3.5], 'find the average of a list', 'compute the arithmetic mean of all elements', 'average the values of a numeric array', 'return the mean value of the numbers'),
        ('median', [2., 2, -3.5], 'find the median of a list', 'calculate the statistical median', 'return the median value in the sequence', 'determine the median number across these values'),
        ('maximum', [4, 3, -3], 'find the maximum number in a list', 'get the largest element of an array', 'pick the greatest list item', 'return the greatest value in this sequence'),
        ('minimum', [-1, 1, -4], 'find the minimum number in a list', 'get the smallest element of an array', 'pick the least list item', 'return the least value in this sequence'),
        ('min_max', [(-1, 4), (1, 3), (-4, -3)], 'return the minimum and maximum in a tuple', 'get the smallest and largest list elements as a pair', 'give both min and max as a tuple', 'give the min and max of the sequence together'),
        ('spread', [5, 2, 1], 'calculate the range of a list', 'find the difference between maximum and minimum', 'return the largest list entry minus the smallest', 'return the spread from the smallest to largest value'),
        ('second_largest', [0, 2, -4], 'find the second largest distinct element', 'return the second highest unique number', 'select the runner up among distinct list values', 'get the next largest list value after the maximum'),
        ('second_smallest', [0, 2, -3], 'find the second smallest distinct element', 'return the second lowest unique number', 'select the second minimum excluding duplicates', 'get the next smallest list value after the minimum'),
        ('ascending', [[-1, 0, 4, 4], [1, 2, 3], [-4, -3]], 'sort a list in ascending order', 'arrange numbers from smallest to largest', 'sort the array in increasing numerical order', 'sort the items in increasing order'),
        ('descending', [[4, 4, 0, -1], [3, 2, 1], [-3, -4]], 'sort a list in descending order', 'arrange numbers from largest to smallest', 'sort the array in decreasing numerical order', 'sort the items in decreasing order'),
        ('is_sorted', [False, True, True], 'check if the list is sorted', 'test for nondecreasing order', 'is the order of the numbers already sorted', 'determine whether the items are sorted in ascending order'),
        ('first', [4, 1, -4], 'get the first element of a list', 'return the first item of an array', 'extract the first value from a sequence', 'extract the initial list element'),
        ('last', [0, 3, -3], 'get the last element of a list', 'return the last item of an array', 'extract the final item from a sequence', 'extract the final list element'),
        ('unique', [[4, -1, 0], [1, 2, 3], [-4, -3]], 'remove duplicates from a list preserving order', 'return a list of unique items in original order', 'deduplicate list entries while maintaining insertion order', 'deduplicate the array without reordering'),
        ('unique_count', [3, 3, 2], 'count distinct items in a list', 'find the number of unique elements', 'how many distinct numbers occur in the sequence', 'how many different values does the list hold'),
        ('all_distinct', [False, True, True], 'check if all elements are unique', 'test whether the list has no duplicates', 'test the array for uniqueness', 'is every element distinct in this list'),
        ('has_duplicates', [True, False, False], 'check if a list contains duplicates', 'detect any repeated values', 'detect if any list element repeats', 'does any list item occur more than once'),
        ('frequency', [{4: 2, -1: 1, 0: 1}, {1: 1, 2: 1, 3: 1}, {-4: 1, -3: 1}], 'count occurrences of each element in a list as a dictionary', 'create a frequency map of the items', 'build a dictionary of occurrence counts', 'return a dictionary containing each value and its frequency'),
        ('evens', [[4, 4, 0], [2], [-4]], 'filter even numbers from a list', 'return only the even elements', 'retain the even list items', 'retain all even integers in the array'),
        ('odds', [[-1], [1, 3], [-3]], 'filter odd numbers from a list', 'return only the odd elements', 'retain the odd list items', 'retain all odd integers in the array'),
        ('positives', [[4, 4], [1, 2, 3], []], 'filter positive numbers from a list', 'return only the elements greater than zero', 'retain the positive list items', 'retain all strictly positive integers in the array'),
        ('negatives', [[-1], [], [-4, -3]], 'filter negative numbers from a list', 'return only the elements less than zero', 'retain the negative list items', 'retain all negative integers in the array'),
        ('no_zeros', [[4, -1, 4], [1, 2, 3], [-4, -3]], 'remove zeros from a list', 'keep only nonzero elements', 'exclude zero values from the array', 'delete every zero in the sequence'),
        ('squares', [[16, 1, 16, 0], [1, 4, 9], [16, 9]], 'square every number in a list', 'return a list of squares', 'map a sequence to its squared values', 'give each element squared in a new list'),
        ('cubes', [[64, -1, 64, 0], [1, 8, 27], [-64, -27]], 'cube every number in a list', 'return a list of cubes', 'map a sequence to its cubed values', 'give each element cubed in a new list'),
        ('doubled', [[8, -2, 8, 0], [2, 4, 6], [-8, -6]], 'double every element in a list', 'multiply each list item by two', 'map a sequence to twice each element', 'give each number doubled in a new array'),
        ('square_sum', [33, 14, 25], 'sum the squares of a list', 'add up the squared elements of an array', 'compute the total of squared array items', 'total the square of every list entry'),
        ('even_sum', [8, 2, -4], 'sum the even numbers in a list', 'add only the even elements', 'total all even array entries', 'total every even integer in the sequence'),
        ('odd_sum', [-1, 4, -3], 'sum the odd numbers in a list', 'add only the odd elements', 'total all odd array entries', 'total every odd integer in the sequence'),
        ('positive_sum', [8, 6, 0], 'sum positive numbers in a list', 'add only elements greater than zero', 'total all positive array entries', 'total every positive integer in the sequence'),
        ('even_count', [3, 1, 1], 'count even numbers in a list', 'find the number of even elements', 'how many even numbers are in this list', 'how many even integers occur in the array'),
        ('odd_count', [1, 2, 1], 'count odd numbers in a list', 'find the number of odd elements', 'how many odd numbers are in this list', 'how many odd integers occur in the array'),
        ('positive_count', [2, 3, 0], 'count positive numbers in a list', 'find the number of elements greater than zero', 'how many positive numbers are in this list', 'how many positive integers occur in the array'),
        ('negative_count', [1, 0, 2], 'count negative numbers in a list', 'find the number of elements less than zero', 'how many negative numbers are in this list', 'how many negative integers occur in the array'),
    ])
    yield from group([([[2, 3], [1, 9]],), ([[0], [7]],), ([],)], [
        ('flatten', [[2, 3, 1, 9], [0, 7], []], 'flatten a list of lists', 'combine nested lists into a single flat list', 'concatenate inner lists to flatten one level', 'make this two dimensional list flat'),
        ('transpose', [[[2, 1], [3, 9]], [[0, 7]], []], 'transpose a matrix', 'swap rows and columns of a matrix', 'return columns as rows in the transposed grid', 'return the matrix transposed as nested lists'),
    ])
    yield from group([([1, 2], [2, 4]), ([3], [3]), ([7], [-2])], [
        ('union', [{1, 2, 4}, {3}, {-2, 7}], 'find the union of two sets', 'return a set of all unique values from both lists', 'combine both sets with union', 'compute their set union'),
        ('intersection', [{2}, {3}, set()], 'find the intersection of two sets', 'return a set of common elements', 'intersect both collections into a set', 'give the set intersection of two sequences'),
        ('difference', [{1}, set(), {7}], 'compute the set difference', 'return a set of items in the first list but not the second', 'obtain the elements exclusive to the first set', 'subtract the second set from the first'),
        ('symmetric_difference', [{1, 4}, set(), {-2, 7}], 'find the symmetric difference of two sets', 'return elements in exactly one set as a set', 'compute set xor using symmetric difference', 'compute the exclusive or of the sets'),
        ('disjoint', [False, False, True], 'check whether two sets are disjoint', 'test if there are no common elements', 'check for disjoint collections', 'are the two input collections disjoint'),
        ('subset', [False, True, False], 'check if the first set is a subset of the second', 'test whether all first list elements occur in the second', 'is the first set contained within the second', 'does the first form a subset of the other'),
        ('common', [[2], [3], []], 'list common elements of two lists in sorted order', 'return the sorted distinct intersection as a list', 'give common numbers as a sorted list without duplicates', 'produce a sorted list of values common to both arrays'),
        ('merged', [[1, 2, 2, 4], [3, 3], [-2, 7]], 'merge two sorted lists', 'combine and sort two lists keeping duplicates', 'merge the sorted arrays into one', 'join both arrays into one sorted list'),
        ('dot', [10, 9, -14], 'calculate the dot product of two vectors', 'sum the pairwise products of two lists', 'compute the inner product of vectors', 'find their scalar product as vectors'),
        ('pairs', [[(1, 2), (2, 4)], [(3, 3)], [(7, -2)]], 'zip two lists into pairs', 'combine corresponding elements into a list of tuples', 'zip both sequences into a list of corresponding pairs', 'pair up matching positions from two arrays'),
        ('mapping', [{1: 2, 2: 4}, {3: 3}, {7: -2}], 'make a dictionary from two lists', 'map keys to values by zipping lists', 'construct a dict from matching arrays of keys and values', 'build a dict using one list for keys and another for values'),
    ])
    yield from group([({'k': 2, 'b': 7},), ({},), ({'r': -1},)], [
        ('invert', [{2: 'k', 7: 'b'}, {}, {-1: 'r'}], 'invert a dictionary', 'swap dictionary keys and values', 'reverse the dictionary mapping', 'reverse a mapping with unique values'),
        ('keys', [['k', 'b'], [], ['r']], 'list the keys of a dictionary', 'extract all dictionary keys as a list', 'get all dict keys in a list', 'get the mapping keys in insertion order as a list'),
        ('values', [[2, 7], [], [-1]], 'list the values of a dictionary', 'extract all dictionary values as a list', 'get all dict values in a list', 'get the mapping values in insertion order as a list'),
        ('sum_values', [9, 0, -1], 'sum the values of a dictionary', 'add all values of a dict', 'total every value in the dictionary', 'get a total across the mapping values'),
    ])
    yield from group([([4, 7, 8], 2), ([], 2), ([0, 1], 3)], [
        ('chunks', [[[4, 7], [8]], [], [[0, 1]]], 'split a list into chunks of size n', 'divide a sequence into batches of n items', 'break the array into consecutive groups of size n', 'chunk an array into groups of the specified size'),
        ('take', [[4, 7], [], [0, 1]], 'take the first n list elements', 'get a list of the first n items', 'slice a prefix of length n from a list', 'keep only the first n values in the array'),
        ('drop', [[8], [], []], 'drop the first n list elements', 'remove the first n items from a list', 'skip n elements at the start', 'skip the first n entries of the array'),
        ('rotate_left', [[8, 4, 7], [], [1, 0]], 'rotate the list left by n', 'shift elements cyclically to the left', 'rotate a sequence n positions to the left', 'perform a left rotation of the array by k'),
        ('rotate_right', [[7, 8, 4], [], [1, 0]], 'rotate the list right by n', 'shift elements cyclically to the right', 'rotate a sequence n positions to the right', 'perform a right rotation of the array by k'),
    ])
    yield from group([(-3, 1, 7), (9, 0, 2), (0, -1, 5)], [
        ('clamp', [1, 2, 0], 'clamp a number between two bounds', 'limit a value to a given minimum and maximum', 'clip a number using lower and upper limits', 'clip the input to the specified range'),
        ('largest_three', [7, 9, 5], 'find the largest of three numbers', 'return the maximum of three values', 'choose the greatest of three values', 'pick the greatest among three integers'),
        ('smallest_three', [-3, 0, -1], 'find the smallest of three numbers', 'return the minimum of three values', 'choose the least of three values', 'pick the least among three integers'),
    ])


def _examples(label, inputs, outputs, descriptions, reserved):
    rule = programs.forms()[label]
    params = [arg.arg for arg in rule.args.args]
    args = ', '.join(params)
    generic = ['v', 'w', 'z'][:len(params)]
    short = ', '.join(generic)
    demonstration = ', '.join(map(repr, inputs[1]))
    expected = repr(outputs[1])
    for description in descriptions[:2]:
        for prompt, name, identifiers in [
            (f'Write a Python function to {description}.', label, params),
            (f'Implement {label}({args}) to {description}.', label, params),
            (f'def solve({short}):\n    """{description.capitalize()}."""', 'solve', generic),
            (f'Create a function named {label} that will {description}.', label, params),
            (f'Python: {description}. Example: assert {label}({demonstration}) == {expected}', label, params),
            (f'Please {description} using a Python function called transform.', 'transform', params),
            (f'Complete the function apply({short}). It should {description}.', 'apply', generic),
        ]:
            yield False, prompt, name, identifiers
    description = descriptions[2]
    yield False, f'In Python, {description} with a function named {label}.', label, params
    yield False, f'Implement run({short}) to {description}.', 'run', generic
    yield False, f'Implement {label}({args}) in Python.', label, params
    yield False, f'Python function: {label}({demonstration}) -> {expected}', label, params

    # Both held-out wrappers and the description are new. The first also uses
    # new identifiers. The second intentionally tests default naming.
    fresh = ['payload', 'other', 'limit'][:len(params)]
    sig = ', '.join(fresh)
    yield True, f'Can you code compute({sig}) in Python? I need it to {reserved}.', 'compute', fresh
    yield True, f'Write a Python function so I can {reserved}.', label, params


def _fit(rows):
    """Fit a sparse multiclass passive-aggressive linear classifier on CPU."""
    raw = [(programs.features(q, programs.request(q)), label) for q, label in rows]
    counts = Counter(key for features, _ in raw for key in features)
    idf = {k: math.log((len(raw) + 1) / (count + 1)) ** .65
           for k, count in sorted(counts.items()) if count >= 2}
    samples = [(programs.vector(features, idf), label) for features, label in raw]
    coefficients = {}
    rng = random.Random(19081)
    for _ in range(4):
        rng.shuffle(samples)
        for values, target in samples:
            scores = programs.scores(coefficients, values)
            correct = scores.pop(target, 0.)
            rival, negative = max(scores.items(), key=lambda pair: pair[1], default=(None, 0.))
            # Unseen classes have implicit zero score.
            if negative < 0:
                rival, negative = None, 0.
            step = min(.75, (1 - correct + negative) / 2)
            if step <= 0:
                continue
            for key, value in values.items():
                column = coefficients.setdefault(key, {})
                column[target] = column.get(target, 0.) + step * value
                if rival:
                    column[rival] = column.get(rival, 0.) - step * value
    return {'idf': idf, 'coefficients': {
        key: {label: round(coef, 6) for label, coef in column.items() if abs(coef) > .001}
        for key, column in coefficients.items()
    }}


def train(held, folder):
    rows, development, targets = [], [], []
    known = set()
    checked = excluded = 0
    for label, inputs, outputs, descriptions, reserved in lessons():
        operation = getattr(programs.Forms, label)
        for args, expected in zip(inputs, outputs, strict=True):
            actual = operation(*args)
            if type(actual) != type(expected) or actual != expected:
                raise ValueError(f'Incorrect trusted production result for {label} on {args!r}')
            checked += 1
        for dev, prompt, name, params in _examples(label, inputs, outputs, descriptions, reserved):
            if held.matches(prompt):
                excluded += 1
                continue
            if prompt in known:
                raise ValueError(f'Duplicate training or development prompt for {label}')
            known.add(prompt)
            answer = programs.render(label, name, params)
            ast.parse(answer)
            if not programs.request(prompt):
                raise ValueError(f'Unparseable generated prompt for {label}')
            if dev:
                development.append((prompt, answer))
            else:
                rows.append((prompt, answer))
                targets.append((prompt, label))
    if not targets or not development:
        raise ValueError('No eligible training or development prompts')
    weights = _fit(targets)
    path = Path(folder) / 'programs.json'
    path.write_text(json.dumps(weights, separators=(',', ':'), sort_keys=True) + '\n')
    saved = json.loads(path.read_text())
    results = [programs.predict(saved, q) for q, _ in development]
    answered = sum(item is not None for item in results)
    correct = sum(got == answer for got, (_, answer) in zip(results, development, strict=True))
    audit = {'train': len(rows), 'dev': len(development), 'excluded': excluded,
             'classes': len({label for _, label in targets}), 'behavior_checks': checked,
             'dev_correct': correct, 'dev_answered': answered,
             'accuracy': correct / len(development), 'coverage': answered / len(development)}
    return audit, rows, development
