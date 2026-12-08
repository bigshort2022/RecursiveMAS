import unittest

from recursive_mas import metrics
from recursive_mas.metrics_v2 import INTERVAL, SOLUTION_SET, answer_kind
from recursive_mas.metrics_v2 import score_math as score_math_v2


class ScopedMathTests(unittest.TestCase):
    def score(self, answer, gold):
        return score_math_v2(answer, gold)

    def test_exact_values_across_the_frozen_format_families(self):
        equal = [
            (r'\frac34', '0.75'), (r'\frac{12}4', '3'), (r'2\frac{1}{4}', '9/4'),
            (r'1,\!024', '1024'), (r'2\sqrt{8}', r'4\sqrt{2}'),
            (r'\sqrt{2}\sqrt{3}', r'\sqrt{6}'), (r'\pi/3 + \pi/6', r'\pi/2'),
            ('(2+3i)(2-3i)', '13'), ('x(x+2)+1', 'x^2+2x+1'),
            (r'2/\pi + 1/\pi', r'\frac{3}{\pi}'), (r'11\sqrt2', r'11\sqrt{2}'),
            ('2x - 12 = 0', 'x=6'), (r'\cot (2x)', r'\cot(2*x)'),
            ('0041_{8}', '41_8'), (r'30^\circ', r'30\text{ degrees}'),
            (r'\$2.50', r'\$5/2'), (r'5\mbox{ inches}^2', r'5\text{square inches}'),
            (r'5\text{cm}^{2}', r'5\mbox{ cm}^2'),
            (r'\text{Ada Lovelace}', r'\mbox{Ada   Lovelace}'),
            (r'\left(1, \frac{3}{4}\right)', '(1,0.75)'), ('4, 5, 6', '4,5,6'),
            (r'(-\infty,3)\cup[3,7)', r'(-\infty,7)'),
            (r't\in[1,2)', r't\in[1,2)'),
            (r'\{2,1\pm\sqrt{5}\}', r'\{1-\sqrt{5},2,1+\sqrt{5}\}'),
            (r'\begin{pmatrix}1/2&3\\4&5\end{pmatrix}', r'\begin{bmatrix}0.5&3\\4&5\end{bmatrix}'),
        ]
        for answer, gold in equal:
            with self.subTest(answer=answer, gold=gold):
                score = self.score(answer, gold)
                self.assertEqual((score.correct, score.prediction_status, score.gold_status), (True, 'ok', 'ok'))

    def test_inequality_requires_correct_domains_and_structure(self):
        different = [
            ('-1.2','-1.9'), ('41_8', '33'), ('41_8', '33_{10}'),
            (r'90^\circ', '90'), (r'\$2', '2'), (r'5\text{feet}', r'5\text{inches}'),
            (r'\text{Ada}', r'\text{Adam}'), ('(1,2)', '(2,1)'), ('1,2,3', '2,1,3'),
            ('[1,2)', '[1,2]'), (r'(0,1)\cup(1,2)', '[0,2]'),
            (r'\{1,2\}', '(1,2)'), (r't\in[1,2)', r'x\in[1,2)'),
            ('x^2=4', 'x=2'), (r'\sqrt{2}', '1.41421356237'), ('1+i','1-i'),
            (r'\begin{pmatrix}1&2\\3&4\end{pmatrix}', r'\begin{pmatrix}1&3\\2&4\end{pmatrix}'),
            (r'\begin{pmatrix}1&2\end{pmatrix}', '(1,2)'),
        ]
        for answer, gold in different:
            with self.subTest(answer=answer, gold=gold):
                score = self.score(answer, gold)
                self.assertFalse(score.correct)
                self.assertEqual((score.prediction_status, score.gold_status), ('ok', 'ok'))

    def test_fail_closed_on_unknown_domains_ambiguous_and_unbounded_forms(self):
        for answer in (r'\boxed{1}\boxed{2}', r'\boxed{1}+2', r'\input{/etc/passwd}', '1/0',
                       'x/x', 'x^(-1)', r'\sqrt{-2}', r'\sqrt{z}', '8_8',
                       r'5\text{cm}^{2', '1/2x',
                       r'\begin{pmatrix}1&2\\3\end{pmatrix}', r'\{1\pm2\pm3\}',
                       r'\cot x-\cot x', 'x^257', ('(' * 40) + '1' + (')' * 40), '1'*1025):
            with self.subTest(answer=answer):
                score = self.score(answer, '1')
                self.assertFalse(score.correct)
                self.assertNotEqual(score.prediction_status, 'ok')

    def assertScores(self, cases, *, kind=None):
        for answer, gold, correct in cases:
            with self.subTest(answer=answer, gold=gold, kind=kind):
                score = score_math_v2(answer, gold, answer_kind=kind)
                self.assertEqual((score.correct, score.prediction_status, score.gold_status), (correct, 'ok', 'ok'))

    def test_mixed_numbers_mean_whole_plus_fraction_in_every_spelling_and_container(self):
        # TeX mixed numbers: a whole part followed by a proper fraction, e.g. 2 1/2 = 5/2; signs apply to the whole.
        self.assertScores([
            (r'2\frac12', '5/2', True), (r'2\frac12', '1', False),
            (r'2\dfrac{1}{2}', '2.5', True), (r'2\tfrac12', '5/2', True), (r'2\tfrac12', '1', False),
            (r'137 \frac{1}{2}', '275/2', True), (r'1\frac{4}{5}', '9/5', True),
            (r'-2\frac12', '-5/2', True), (r'-2\frac12', '-3/2', False), (r'+3\frac14', '13/4', True),
            (r'1 - 2\frac12', '-3/2', True),
            (r'\{2\frac12, 1\}', r'\{1, 5/2\}', True), (r'\{2\frac12\}', r'\{1\}', False),
            (r'(1\frac12, 2)', '(3/2, 2)', True), (r'[1\frac12, 2)', '[1.5, 2)', True),
            (r'\begin{pmatrix}2\frac12&1\end{pmatrix}', r'\begin{pmatrix}5/2&1\end{pmatrix}', True),
            (r'2\frac12\text{ inches}', r'2.5\text{ inches}', True),
            # Explicit multiplication is never read as a mixed number.
            (r'2\cdot\frac12', '1', True), (r'2\times\frac12', '1', True), (r'2*\frac12', '1', True),
            (r'2(\frac12)', '1', True), (r'2\cdot\frac12', '5/2', False),
            (r'x\frac12', 'x/2', True),
            # An unbraced TeX superscript takes one token, so the fraction multiplies the power.
            (r'x^2\frac12', 'x^2/2', True), (r'3^2\frac14', '9/4', True), (r'3^{-2}\frac12', '1/18', True),
            (r'x^2\frac12', 'x^2', False), (r'x^{2}\frac12', 'x^2/2', True),
        ])
        for answer in (r'2\frac32', r'2\frac{x}{3}', r'2\frac{\sqrt2}{2}', r'2\frac12^2', r'1.5\frac12',
                       r'2\frac{1+1}{3}', r'2\frac{0}{3}', r'2\frac{1}{0}'):
            with self.subTest(answer=answer):
                score = score_math_v2(answer, '5/2')
                self.assertFalse(score.correct)
                self.assertNotEqual(score.prediction_status, 'ok')

    def test_solution_sets_are_unordered_only_when_gold_or_question_declares_them(self):
        self.assertScores([
            # Explicit set golds, including plus/minus, accept a bare enumeration of exactly the same set.
            (r'1+\sqrt5, 1-\sqrt5', r'1\pm\sqrt5', True), (r'1-\sqrt{19}, 1+\sqrt{19}', r'1 \pm \sqrt{19}', True),
            (r'1+\sqrt5', r'1\pm\sqrt5', False), (r'1+\sqrt5, 1-\sqrt5, 2', r'1\pm\sqrt5', False),
            (r'1+\sqrt5, 1+\sqrt5', r'1\pm\sqrt5', False), ('2, 1', r'\{1,2\}', True),
            ('(2, 1)', r'\{1,2\}', False),
            # Without set evidence, a bare list keeps its order, as do coordinates and sequences.
            ('3, -2', '-2, 3', False), ('(3, -2)', '(-2, 3)', False), (r'\{3, -2\}', '-2, 3', False),
        ])
        self.assertScores([
            ('3, -2', '-2, 3', True), ('-2, 3', '-2, 3', True), (r'\{3,-2\}', '-2, 3', True),
            ('-2', '-2, 3', False), ('-2, 3, 4', '-2, 3', False), ('3, 3, -2', '-2, 3', False),
            ('(3, -2)', '-2, 3', False), ('(-2, 3)', '-2, 3', False), ('[-2, 3]', '-2, 3', False),
            ('1', '1', True), ('1, 2', '1', False),
        ], kind=SOLUTION_SET)
        with self.assertRaises(ValueError):
            score_math_v2('1', '1', answer_kind='ordered_list')

    def test_answer_kind_comes_only_from_explicit_question_wording(self):
        # Wording of the pinned MATH-500 (HuggingFaceH4/MATH-500@6e4ed1a) questions with comma, plus/minus
        # or ambiguous parenthesized interval golds.
        declared = {
            '$  Enter all such integers, separated by commas.': SOLUTION_SET,
            '\\]Enter the real roots, separated by commas.': SOLUTION_SET,
            '\\]Enter all the solutions, separated by commas.': SOLUTION_SET,
            '\\]Enter all the integer roots, separated by commas.': SOLUTION_SET,
            'Enter all the possible values, separated by commas.': SOLUTION_SET,
            'Find the roots of $(x - 3)^3 + (x -7)^3 = (2x - 10)^3.$': SOLUTION_SET,
            'Find the real roots of \\[\\frac{x+1}{x-4} = 2\\]': SOLUTION_SET,
            'Find all the integer roots of \\[x^4 + 5x^3 + 9x^2 - x - 14 = 0.\\]': SOLUTION_SET,
            'Find all solutions to $x^2 = 4$.': SOLUTION_SET,
            'Express your answer in interval notation.': INTERVAL,
        }
        for question, kind in declared.items():
            with self.subTest(question=question):
                self.assertEqual(answer_kind(f'Solve it. {question}'), kind)
        for question in ('Compute the sum of the roots of $g$.',
                         'Find the number of different possible rational roots of this polynomial.',
                         'Find the product of the $y$-coordinates of all the distinct solutions $(x,y)$.',
                         'Enter the ordered pair $(a,b).$', 'Enter the values of $a$ and $b$, separated by commas.',
                         'Find the values of $a$ and $b$.', 'Find the coordinates of the vertex.',
                         'Find the roots of $f$. Express your answer in interval notation.'):
            with self.subTest(question=question):
                self.assertIsNone(answer_kind(question))

    def test_interval_kind_reads_pairs_and_membership_only_when_the_question_requests_intervals(self):
        gold = r'(-\sqrt{3}, \sqrt{3})'
        self.assertScores([
            (r'(-\sqrt3, \sqrt3)', gold, True), (r'x \in (-\sqrt{3}, \sqrt{3})', gold, True),
            (r'[-\sqrt3, \sqrt3]', gold, False), (r'(-\sqrt3, \sqrt3]', gold, False),
            (r'(-\sqrt2, \sqrt3)', gold, False), (r'(-\sqrt3, 2)', gold, False),
            ('[-2,7]', r'x \in [-2,7]', True), ('(0, 1)', '(0, 1]', False), ('3', '3', True),
            ('(12,102)', '(12, 102)', True), ('(12,102)', '[12, 102]', False),
            (r'(0,1]\cup[1,2)', '(0,2)', True), ('(0,2)', r'(0,1]\cup[1,2)', True),
            (r'(0,1)\cup(1,2)', '(0,2)', False), ('[1,2)', '(1,2)', False),
        ], kind=INTERVAL)
        # Without the question's request, an open pair may be a point or an interval, and membership names a
        # variable a bare interval lacks: comparing those notations is unresolved, in either direction.
        for answer, expected in ((r'(0,1]\cup[1,2)', '(0,2)'), ('(0,2)', r'(0,1]\cup[1,2)'),
                                 (r'x \in (-\sqrt{3}, \sqrt{3})', gold), (gold, r'x\in(-\sqrt3,\sqrt3)'),
                                 ('[-2,7]', r'x \in [-2,7]'), (r'x \in [-2,7]', '[-2,7]'),
                                 ('[1,2)', '(1,2)'), (r'(0,1)\cup(1,2)', '(0,2)')):
            with self.subTest(answer=answer, gold=expected):
                score = score_math_v2(answer, expected)
                self.assertEqual((score.correct, score.prediction_status, score.gold_status),
                                 (False, 'unsupported', 'ok'))
        self.assertScores([
            (r'(-\sqrt3, \sqrt3)', gold, True), ('(2, 1)', '(1, 2)', False), ('(1, 2, 3)', '[1, 3]', False),
            (r'[0,1]\cup[1,2]', '[0,2]', True), ('[0,2)', '[0,2]', False),
            (r'x\in[0,2)', r'x \in [0, 2)', True), (r'x\in[0,2)', r'x\in[0,2]', False),
        ])
        for answer in ('(1, 2, 3)', '(2, 1)'):
            with self.subTest(answer=answer):
                self.assertNotEqual(score_math_v2(answer, '(1, 2)', answer_kind=INTERVAL).prediction_status, 'ok')

    def test_irrational_interval_endpoints_are_ordered_exactly_or_left_unsupported(self):
        # Hand-checked orders: sqrt2 < 2 since 2 < 4; 1+sqrt2 > 2 since sqrt2 > 1; 3-sqrt5 > 0 since 9 > 5;
        # 1 - sqrt2 < 0; sqrt3 + sqrt2 and 1 + sqrt2 + pi are sums of positive terms;
        # pi lies in (3.14159265358979, 3.14159265358980), so pi/4 < 1 and 3 < pi < 22/7.
        for interval in (r'(\sqrt2, 2)', r'[2, 1+\sqrt2]', r'(0, 3-\sqrt5)', r'(1-\sqrt2, 0)', r'(-\sqrt3, \sqrt3)',
                         r'[\pi/4, 1]', r'(3, \pi)', r'(\pi, \frac{22}{7})', r'(-\infty, \sqrt2]', r'[\sqrt2, \sqrt2]',
                         r'(-\sqrt2, \sqrt3)', r'(-\pi, 1+\sqrt2)'):
            with self.subTest(interval=interval):
                score = score_math_v2(interval, interval, answer_kind=INTERVAL)
                self.assertEqual((score.correct, score.prediction_status, score.gold_status), (True, 'ok', 'ok'))
        for interval in (r'[2, \sqrt2]', r'(1+\sqrt2, 2)', r'(3-\sqrt5, 0)', r'(0, 1-\sqrt2)', r'(\sqrt3, -\sqrt3)',
                         r'(1, \pi/4)', r'(\pi, 3)', r'(\sqrt2, \sqrt2)', r'[\sqrt2, \sqrt2)'):
            with self.subTest(interval=interval):
                score = score_math_v2(interval, '(0, 1)', answer_kind=INTERVAL)
                self.assertEqual((score.correct, score.prediction_status), (False, 'malformed'))
        # No exact decision procedure here: two radicals, a radical against pi, or a complex endpoint.
        for interval in (r'(\sqrt2, \sqrt3)', r'(\sqrt2+\sqrt3, 4)', r'(\sqrt{10}, \pi)', r'(i, 2i)', r'(\pi, \pi^2)'):
            with self.subTest(interval=interval):
                score = score_math_v2(interval, '(0, 1)', answer_kind=INTERVAL)
                self.assertEqual((score.correct, score.prediction_status), (False, 'unsupported'))

    def test_explicit_set_gold_keeps_set_meaning_unless_the_question_contradicts_it(self):
        # A plus/minus or braced gold is a finite set: a bare enumeration of it matches untyped or under a
        # declared solution set, while an interval request contradicts it and the gold fails closed.
        for kind in (None, SOLUTION_SET):
            self.assertScores([
                (r'1-\sqrt5, 1+\sqrt5', r'1\pm\sqrt5', True), ('3, 1', r'\{1, 3\}', True),
                ('3', r'\{1, 3\}', False), ('1, 3, 5', r'\{1, 3\}', False), ('(1, 3)', r'\{1, 3\}', False),
            ], kind=kind)
        for gold in (r'1\pm\sqrt5', r'\{1, 3\}'):
            with self.subTest(gold=gold):
                score = score_math_v2(r'1-\sqrt5, 1+\sqrt5', gold, answer_kind=INTERVAL)
                self.assertFalse(score.correct)
                self.assertNotEqual(score.gold_status, 'ok')

    def test_lossless_unit_spellings_keep_their_quantity(self):
        self.assertScores([
            (r'30^{\circ}', r'30^\circ', True), (r'30^{ \circ }', r'30\text{ degrees}', True),
            ('30°', r'30^\circ', True), (r'\frac{270}{7}^\circ', r'\frac{270}7\text{ degrees}', True),
            (r'30^{\circ}', '30', False), (r'30^{\circ}', r'60^\circ', False),
            (r'30^{\circ}', r'30\text{ inches}', False),
            # Percent is exact x/100, never the bare number.
            (r'12\%', '3/25', True), (r'12\%', '0.12', True), ('12%', r'\frac{3}{25}', True),
            (r'\boxed{12.5\%}', '1/8', True), (r'12\%', '12', False), (r'12\%', '13/100', False),
            (r'12\%', r'12^\circ', False),
        ])

    def test_markers_and_functions_bind_one_operand_and_grouped_thousands_never_split(self):
        # Valid single-operand forms keep their exact meaning; wrong values stay wrong.
        self.assertScores([
            (r'\cot\frac{\pi}{8}', r'\cot(\pi/8)', True), (r'\cot{2x}', r'\cot(2x)', True),
            (r'\cot(1)', r'\cot 1', True),
            (r'-5\%', '-1/20', True), (r'\frac{1}{2}\%', '1/200', True), (r'12\%', r'13\%', False),
            (r'-30^\circ', r'-30\text{ degrees}', True), (r'90^\circ', r'60^\circ', False),
            (r'\frac{5}{2}\text{ cm}', r'2.5\text{ cm}', True), (r'5\text{ cm}', r'8\text{ cm}', False),
            (r'\$2.50', r'\$\frac52', True), (r'\$3', r'\$4', False),
            ('2,500', '2500', True), (r'\$32,\!348', r'\$32348', True), ('1,000,000', '10^6', True),
            ('2,500', '2, 500', False), ('3, 5, 7', '3,5,7', True),
            (r'(2,12) \cup (12,102)', r'(2, 12)\cup(12, 102)', True), (r'(2,12) \cup (12,102)', '(2, 102]', False),
        ])
        # Trailing arithmetic is not the marker's or function's operand, so it is refused, never merged.
        for answer, gold in ((r'\cot 1 + 1', r'\cot 2'), (r'\cot(1) \cdot 2', r'\cot 2'), (r'\cot 2x', r'\cot(2x)'),
                             (r'1 + 5\%', r'6\%'), (r'90 - 30^\circ', r'60^\circ'),
                             (r'3 + 5\text{ cm}', r'8\text{ cm}'), (r'\$ 1 + 2', r'\$3'), (r'\$1+\$2', r'\$3'),
                             ('2,500+1', '2, 501'), ('1, 2,500', '1, 2500'), ('(1,000, 2)', '(1000, 2)'),
                             (r'\{1,000, 2\}', r'\{1000, 2\}'), ('[1,000, 2,000]', '[1000, 2000]')):
            with self.subTest(answer=answer, gold=gold):
                score = score_math_v2(answer, gold)
                self.assertEqual(score.gold_status, 'ok')
                self.assertFalse(score.correct)
                self.assertNotEqual(score.prediction_status, 'ok')

    def test_unevaluated_cot_is_refused_unless_both_sides_have_the_same_form(self):
        # Oracle: cot(pi/4) = 1 = cot(5pi/4) and cot(pi/2) = 0 exactly, so a differing form may still be equal;
        # the scorer never evaluates cot, so only the identical form is decidable and a mismatch is refused.
        self.assertScores([(r'\cot(\frac{\pi}{4})', r'\cot\frac{\pi}{4}', True), (r'\cot(x^2)', r'\cot{x^2}', True)])
        for answer, gold in ((r'\cot(\frac{\pi}{4})', '1'), (r'\cot(\frac{\pi}{4})', r'\cot(\frac{5\pi}{4})'),
                             (r'\cot\frac{\pi}{2}', '0'), (r'\cot 1', r'\cot 2'), (r'\cot(x^2)', r'\cot x')):
            for prediction, expected in ((answer, gold), (gold, answer)):
                with self.subTest(prediction=prediction, gold=expected):
                    score = score_math_v2(prediction, expected)
                    self.assertEqual((score.correct, score.prediction_status, score.gold_status), (False, 'unsupported', 'ok'))
        # Unevaluated sin and tan were already refused at parse time and stay so.
        for prediction in (r'\tan(\frac{\pi}{4})', r'\sin\frac{\pi}{6}'):
            with self.subTest(prediction=prediction):
                self.assertEqual(score_math_v2(prediction, '1').prediction_status, 'unsupported')

    def test_exponents_function_arguments_and_divisors_follow_one_token_ownership(self):
        # TeX takes one token for an unbraced superscript; cot(2)^2 means (cot 2)^2, never cot 4.
        self.assertScores([
            ('2^{10}', '1024', True), ('2^(10)', '1024', True), ('x^{23}', 'x^{23}', True), ('x^2', 'x^{2}', True),
            ('3^{-2}', '1/9', True), ('3^(-2)', '1/9', True), (r'\cot(x^2)', r'\cot{x^2}', True), (r'\cot\frac{\pi}{8}', r'\cot(\pi/8)', True),
            (r'1/(2\frac{1}{2})', '2/5', True), (r'1/2 \cdot \frac{1}{2}', '1/4', True),
            ('2^{10}', '1000', False),
        ])
        for answer, gold in ((r'\cot(2)^2', r'\cot 4'), (r'\cot(x)^2', r'\cot(x^2)'), (r'\cot x^2', r'\cot(x^2)'),
                             ('x^23', 'x^{23}'), ('2^10', '1024'), ('x^23', '3x^2'),
                             (r'1/2\frac{1}{2}', '2/5'), (r'1/2\frac{1}{2}', '1/4')):
            with self.subTest(answer=answer, gold=gold):
                score = score_math_v2(answer, gold)
                self.assertEqual(score.gold_status, 'ok')
                self.assertFalse(score.correct)
                self.assertNotEqual(score.prediction_status, 'ok')

    def test_a_signed_unbraced_exponent_is_unsupported_in_v2_only(self):
        # TeX superscripts only the sign in 2^-1 while plain text reads 2^(-1) = 1/2: two readings, so v2 refuses.
        self.assertScores([(r'2^{-1}', r'\frac12', True), ('2^(-1)', '0.5', True), (r'2^{+1}', '2', True),
                           ('2^3', '8', True), (r'2^{-1}', '2', False)])
        for signed in ('2^-1', '2^+1', r'2^\pm1', '2^−1', 'x^-2', r'\pi^-1', '2^--1'):
            for answer, gold in ((signed, r'\frac12'), (r'\frac12', signed)):
                with self.subTest(answer=answer, gold=gold):
                    score = score_math_v2(answer, gold)
                    self.assertFalse(score.correct)
                    self.assertEqual(score.prediction_status if answer == signed else score.gold_status, 'unsupported')
        # v1 is frozen: it still reads the signed digit as the exponent.
        self.assertEqual(metrics.score_math('2^-1', r'\frac{1}{2}'), metrics.Score(True, 'ok', 'ok'))

    def test_explicit_order_requests_keep_ordered_semantics(self):
        for question in ('Enter the three integers, separated by commas, in increasing order.',
                         'Find the roots of $p(x)$ in increasing order, separated by commas.',
                         'Enter all the solutions, separated by commas, from least to greatest.',
                         'Find all the solutions to $x^3=x$. List them in decreasing order.'):
            with self.subTest(question=question):
                kind = answer_kind(question)
                self.assertIsNone(kind)
                self.assertScores([('3, 4, 5', '3, 4, 5', True), ('5, 3, 4', '3, 4, 5', False)], kind=kind)
        self.assertEqual(answer_kind('Enter all the solutions, separated by commas.'), SOLUTION_SET)
        self.assertScores([('5, 3, 4', '3, 4, 5', True)], kind=SOLUTION_SET)

    def test_grouping_shaped_commas_never_gain_a_set_reading(self):
        # 1,000 is one thousand or {1, 0}; 2,500 against {2, 500} is one number or two: unresolved, never correct.
        for answer, gold, kind in (('1,000', r'\{0, 1\}', None), ('2,500', r'\{2, 500\}', None),
                                   ('1,050', r'\{1, 50\}', None), ('1,000', '0, 1', SOLUTION_SET),
                                   ('1,050', '50, 1', SOLUTION_SET)):
            with self.subTest(answer=answer, gold=gold):
                score = score_math_v2(answer, gold, answer_kind=kind)
                self.assertEqual((score.correct, score.prediction_status, score.gold_status),
                                 (False, 'ambiguous', 'ok'))
        for answer, gold in (('0, 1', '1,000'), ('1, 50', '1,050')):
            with self.subTest(answer=answer, gold=gold):
                score = score_math_v2(answer, gold, answer_kind=SOLUTION_SET)
                self.assertEqual((score.correct, score.prediction_status, score.gold_status),
                                 (False, 'ok', 'ambiguous'))
        self.assertScores([('0, 1', r'\{1, 0\}', True), ('2, 500', r'\{2, 500\}', True), ('1,000', '1000', True),
                           (r'1,\!000', '1000', True), ('1000, 2', r'\{2, 1000\}', True)])
        self.assertScores([('-2,100', '100, -2', True), ('1, 0', '0, 1', True)], kind=SOLUTION_SET)

    def test_declared_solution_sets_split_commas_before_any_thousands_reading(self):
        self.assertScores([
            ('100, -2', '-2,100', True), ('2, -100', '-2,100', False), ('-2100', '-2,100', False),
            (r'1,\!000', '1000', True),
        ], kind=SOLUTION_SET)
        self.assertScores([('-2100', '-2,100', True), (r'1,\!000', '1000', True)])

    def test_unresolved_notation_is_unsupported_and_resolved_forms_keep_their_values(self):
        # Scientific notation versus the symbol e, a word versus a product of variables, and an equation
        # versus an untyped scalar are unresolved: no confident verdict either way.
        for answer, gold in (('2e+1', '20'), ('2e+1', '1+2e'), ('3e-2', '0.03'), ('1e3', '1000'),
                             ('on', r'\text{no}'), ('dod', r'\text{odd}'), ('odd', r'\text{odd}'), ('xy', 'x*y'),
                             ('x = 5', '5'), (r'\boxed{x=5}', '5'), ('6', 'x=6')):
            with self.subTest(answer=answer, gold=gold):
                score = score_math_v2(answer, gold)
                self.assertEqual((score.correct, score.prediction_status, score.gold_status),
                                 (False, 'unsupported', 'ok'))
        for gold in ('no', 'odd', '2e+1'):
            with self.subTest(gold=gold):
                self.assertEqual(score_math_v2(gold, gold).gold_status, 'unsupported')
        self.assertScores([
            ('2e + 1', '1+2e', True), ('2e', 'e*2', True), ('0.03', '3/100', True), ('1,000', '1000', True),
            (r'\text{odd}', r'\text{odd}', True), (r'\text{odd}', r'\text{even}', False),
            ('x*y', 'y*x', True), ('2*x*y', 'x*y+x*y', True), ('x*y', 'x*x', False),
            ('x=5', 'x = 5', True), ('2x-12=0', 'x=6', True), ('x=5', 'x=6', False), ('5', '10/2', True),
        ])

    def test_equations_normalize_only_by_an_exactly_invertible_coefficient(self):
        # Hand-solved roots: sqrt2 x = 2 has the root sqrt2; sqrt3 y = x is y = (sqrt3/3) x; pi x = 2 pi has the
        # root 2; i x = 1 has the root -i. A two-term coefficient such as (1 + sqrt2) is not normalized.
        self.assertScores([
            (r'\sqrt2 x=2', r'x=\sqrt2', True), (r'x=\sqrt2', r'\sqrt2 x=2', True), (r'\sqrt2 x=2', 'x=2', False),
            (r'\sqrt{3}y=x', r'y=\frac{\sqrt3}{3}x', True), (r'\sqrt{3}y=x', r'y=\sqrt3 x', False),
            ('2x=10', 'x=5', True), ('3y=6x', 'y=2x', True), ('2x=10', 'x=4', False),
            (r'\pi x=2\pi', 'x=2', True), (r'\pi x=2', r'x=\frac{2}{\pi}', True), (r'\pi x=2', 'x=2', False),
            ('i*x=1', 'x=-i', True), ('i*x=1', 'x=i', False),
        ])
        prediction = score_math_v2(r'(1+\sqrt2)x=1', r'x=\sqrt2-1')
        self.assertEqual((prediction.correct, prediction.prediction_status, prediction.gold_status),
                         (False, 'unsupported', 'ok'))
        self.assertEqual(score_math_v2(r'x=\sqrt2-1', r'(1+\sqrt2)x=1').gold_status, 'unsupported')

    def test_v1_remains_scalar_only(self):
        verdict = metrics.score_math(r'\frac34', '3/4')
        self.assertEqual((verdict.correct, verdict.prediction_status), (False, 'unsupported'))
        self.assertTrue(metrics.score_math(r'\frac{3}{4}', '3/4').correct)


if __name__ == '__main__':
    unittest.main()
