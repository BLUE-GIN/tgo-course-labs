"""Биграммная модель и BPE на тексте «Войны и мира»."""

import argparse  # Читает аргументы командной строки.
import json  # Сохраняет результаты в формате JSON.
import math  # Даёт логарифм и экспоненту для оценки модели.
import random  # Позволяет воспроизвести случайный выбор слов.
import re  # Выделяет русские слова из исходного текста.
from collections import Counter, defaultdict  # Счётчики и словари с начальными значениями.
from itertools import pairwise  # Перебирает соседние элементы последовательности.
from pathlib import Path  # Строит пути независимо от текущей папки.
from urllib.request import urlopen  # Скачивает текст романа.

HERE = Path(__file__).resolve().parent  # Находим папку самого скрипта.
ARTIFACTS = HERE / "artifacts"  # Сюда запишем результаты.
CORPUS = HERE / "corpus.txt"  # Кэшируем исходный текст рядом со скриптом.
# Фиксированный источник корпуса из задания.
CORPUS_URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
WORD_PATTERN = re.compile(r"[а-я]+(?:-[а-я]+)*")  # Сохраняем дефисы внутри слов.
UNKNOWN = "<unk>"  # Один токен для всех слов вне обучающего словаря.
END_OF_WORD = "</w>"  # Отдельный символ конца слова для BPE.
SEED = 42  # Фиксируем случайность для воспроизводимости.


def load_words() -> list[str]:
    """Скачать корпус при первом запуске и выделить слова."""
    if not CORPUS.exists():  # При повторном запуске берём локальную копию.
        with urlopen(CORPUS_URL, timeout=30) as response:  # Закроем соединение после чтения.
            raw_text = response.read()  # Читаем ответ целиком до записи в кэш.
        raw_text.decode("utf-8-sig")  # Проверяем кодировку перед сохранением.
        CORPUS.write_bytes(raw_text)  # Сохраняем исходные байты.
    text = CORPUS.read_text(encoding="utf-8-sig")  # Читаем UTF-8 с поддержкой BOM.
    return WORD_PATTERN.findall(text.lower().replace("ё", "е"))  # Нормализуем регистр и букву «ё».


class BigramModel:
    """Модель вероятности следующего слова по одному предыдущему."""

    def fit(self, words: list[str]) -> None:
        self.word_counts = Counter(words)  # Считаем все слова в обучающей части.
        self.vocabulary = sorted(self.word_counts.keys() | {UNKNOWN})  # Фиксируем порядок выборки.
        self.transitions = defaultdict(Counter)  # Для каждого слова заведём счётчик продолжений.
        for previous, current in pairwise(words):  # Берём каждую пару соседних слов.
            self.transitions[previous][current] += 1  # Считаем переход между ними.
        # В знаменателе учитываем только появления слова с продолжением.
        self.context_counts = {word: sum(row.values()) for word, row in self.transitions.items()}

    def normalize(self, word: str) -> str:
        return word if word in self.word_counts else UNKNOWN  # Объединяем незнакомые слова.

    def pair_count(self, previous: str, current: str) -> int:
        row = self.transitions.get(self.normalize(previous), {})  # Ищем строку переходов.
        return row.get(self.normalize(current), 0)  # Для новой пары счётчик равен нулю.

    def prob(self, previous: str, current: str, alpha: float = 0.01) -> float:
        count = self.pair_count(previous, current)  # Берём частоту нужного перехода.
        total = self.context_counts.get(self.normalize(previous), 0)  # Суммируем все продолжения.
        return (count + alpha) / (total + alpha * len(self.vocabulary))  # Сглаживание Лапласа.

    def logprob(self, words: list[str], alpha: float = 0.01) -> float:
        # Первое слово служит контекстом и собственного слагаемого не даёт.
        return math.fsum(math.log(self.prob(a, b, alpha)) for a, b in pairwise(words))

    def generate(self, start: str, temperature: float, rng: random.Random) -> list[str]:
        words = [start]  # Начальное слово входит в итоговые тридцать.
        alpha = 0.01  # Используем то же сглаживание, что и при сравнении фраз.
        for _ in range(29):  # Добавляем ровно 29 продолжений.
            row = self.transitions.get(self.normalize(words[-1]), {})  # Берём переходы из контекста.
            # Общий знаменатель вероятностей сократится при нормировке весов.
            weights = [(row.get(word, 0) + alpha) ** (1 / temperature) for word in self.vocabulary]
            words.append(rng.choices(self.vocabulary, weights=weights)[0])  # Выбираем по весам.
        return words  # Возвращаем последовательность для записи в JSON.


def bigram_report(words: list[str], counts: Counter) -> dict:
    """Обучить модель и собрать результаты на отложенном тексте."""
    split = len(words) * 9 // 10  # Определяем границу между первыми 90 % и последними 10 %.
    train, validation = words[:split], words[split:]  # Сохраняем порядок слов в романе.
    model = BigramModel()  # Создаём модель.
    model.fit(train)  # Обучаем счётчики на первой части.
    sentence = validation[:12]  # Берём первые 12 слов отложенного текста.
    shuffled = sentence.copy()  # Сохраняем исходный порядок в отдельном списке.
    rng = random.Random(SEED)  # Делаем перемешивание и генерацию повторяемыми.
    rng.shuffle(shuffled)  # Меняем порядок, сохраняя состав слов.
    generation = []  # Здесь будут шесть образцов генерации.
    for temperature in (0.5, 1.0, 2.0):  # Пробуем три температуры.
        for start in ("князь", "она"):  # Для каждой температуры берём два старта.
            generation.append({  # Записываем параметры вместе с результатом.
                "temperature": temperature,  # Температура управляет разбросом выбора.
                "start": start,  # Сохраняем заданное первое слово.
                "text": " ".join(model.generate(start, temperature, rng)),  # Склеиваем 30 слов.
            })
    perplexity = {}  # Храним оценку для каждого коэффициента сглаживания.
    for label in ("1", "0.1", "0.01"):  # Используем строковые ключи из задания.
        score = model.logprob(validation, float(label))  # Суммируем логарифмы переходов.
        perplexity[label] = math.exp(-score / (len(validation) - 1))  # Усредняем по парам.
    return {  # Собираем отчёт по заданной схеме.
        "corpus": CORPUS_URL,  # Источник текста.
        "words": len(words),  # Число слов во всём корпусе.
        "train_words": len(train),  # Размер обучающей части.
        "val_words": len(validation),  # Размер отложенной части.
        "vocab_size": len(counts),  # Число уникальных слов во всём корпусе.
        "top20": counts.most_common(20),  # Двадцать слов с наибольшей частотой.
        "perplexity": perplexity,  # Перплексия при трёх значениях альфа.
        "likelihood": {  # Сравнение исходного и перемешанного порядка.
            "sentence": " ".join(sentence),  # Исходные слова.
            "shuffled": " ".join(shuffled),  # Те же слова после перемешивания.
            "alpha": 0.01,  # Коэффициент в обоих вызовах logprob.
            "logprob_sentence": model.logprob(sentence),  # Оценка исходной фразы.
            "logprob_shuffled": model.logprob(shuffled),  # Оценка перемешанной фразы.
            # Считаем переходы, у которых без сглаживания была бы нулевая вероятность.
            "unseen_pairs_in_sentence": sum(model.pair_count(a, b) == 0 for a, b in pairwise(sentence)),
        },
        "generation": generation,  # Все образцы генерации.
    }


def initial_symbols(word: str) -> list[str]:
    return [*word, END_OF_WORD]  # Разбиваем слово на символы и добавляем границу.


def merge_pair(symbols: list[str], pair: tuple[str, str]) -> list[str]:
    """Слить выбранную пару во всех непересекающихся позициях слева направо."""
    merged = []  # Собираем новую последовательность.
    index = 0  # Начинаем с первого символа.
    while index < len(symbols):  # Обходим исходную последовательность.
        # Проверяем, что у текущего символа есть сосед справа и пара совпадает.
        if index + 1 < len(symbols) and (symbols[index], symbols[index + 1]) == pair:
            merged.append("".join(pair))  # Заменяем два соседних символа одним.
            index += 2  # Пропускаем оба использованных символа.
        else:  # В этой позиции правило не сработало.
            merged.append(symbols[index])  # Переносим символ без изменения.
            index += 1  # Переходим к следующей позиции.
    return merged  # Возвращаем слово с одним шагом BPE.


def learn_merges(counts: Counter, limit: int) -> list[tuple[str, str]]:
    """Обучить BPE, пересчитывая пары только в изменившихся словах."""
    # Порог в пять появлений ограничивает объём работы с редкими словами.
    forms = {word: initial_symbols(word) for word, count in counts.items() if count >= 5}
    pair_counts = Counter()  # Общие частоты пар с учётом числа появлений каждого слова.
    pair_words = defaultdict(set)  # Индекс слов, в которых встречается каждая пара.
    for word, symbols in forms.items():  # Строим первоначальные частоты и индекс.
        for pair, count in Counter(pairwise(symbols)).items():  # Учитываем повторы пары внутри слова.
            pair_counts[pair] += count * counts[word]  # Взвешиваем по частоте слова.
            pair_words[pair].add(word)  # Запоминаем, где искать пару при слиянии.
    merges = []  # Позиция в этом списке задаёт приоритет слияния.
    for _ in range(limit):  # Обучаем указанное число правил.
        if not pair_counts:  # Проверяем, остались ли пары для слияния.
            raise ValueError("В корпусе закончились пары до достижения числа слияний.")  # Явно сообщаем о неполном обучении.
        best = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))  # Ничьи решает порядок строк.
        merges.append(best)  # Записываем выбранную пару.
        for word in tuple(pair_words[best]):  # Снимок нужен, потому что индекс меняется.
            old_symbols = forms[word]  # Берём форму слова до слияния.
            new_symbols = merge_pair(old_symbols, best)  # Сливаем выбранную пару.
            forms[word] = new_symbols  # Сохраняем форму для следующих шагов.
            old_pairs = Counter(pairwise(old_symbols))  # Считаем старые пары в этом слове.
            new_pairs = Counter(pairwise(new_symbols))  # Считаем новые пары в этом слове.
            for pair in old_pairs.keys() | new_pairs.keys():  # Обходим пары обеих форм.
                change = (new_pairs[pair] - old_pairs[pair]) * counts[word]  # Изменение частоты.
                pair_counts[pair] += change  # Обновляем общую частоту.
                if pair in new_pairs:  # Проверяем, осталась ли пара в новой форме слова.
                    pair_words[pair].add(word)  # Регистрируем слово для этой пары.
                else:
                    pair_words[pair].remove(word)  # Убираем слово из индекса этой пары.
                if pair_counts[pair] == 0:  # Если пара исчезла из всех слов, удаляем обе записи.
                    del pair_counts[pair]  # Исключаем пару из кандидатов на слияние.
                    del pair_words[pair]  # Освобождаем пустой набор слов.
    return merges  # Правила упорядочены от первого слияния к последнему.


def encode(word: str, ranks: dict[tuple[str, str], int]) -> list[str]:
    """Разбить слово по выученным правилам в порядке их приоритета."""
    symbols = initial_symbols(word)  # Начинаем с букв и маркера конца.
    while len(symbols) > 1:  # Для слияния нужно как минимум два символа.
        # Храним ранг и позицию каждой пары, для которой есть правило.
        candidates = [(ranks[pair], i) for i, pair in enumerate(pairwise(symbols)) if pair in ranks]
        if not candidates:  # Выходим, когда ни одно правило больше не подходит.
            break  # Текущая последовательность уже окончательная.
        _, index = min(candidates)  # Берём наименьший ранг и левую позицию при равенстве.
        symbols[index:index + 2] = [symbols[index] + symbols[index + 1]]  # Сливаем соседей.
    return symbols  # Оставшиеся элементы и есть токены слова.


def bpe_report(counts: Counter, limit: int) -> dict:
    """Обучить BPE и оценить разбиение по всем словам корпуса."""
    merges = learn_merges(counts, limit)  # Учим правила на достаточно частых словах.
    ranks = {}  # Сопоставим каждой паре её первый ранг.
    for rank, pair in enumerate(merges):  # Обходим правила в порядке обучения.
        ranks.setdefault(pair, rank)  # При повторе сохраняем исходный приоритет.
    tokens_bpe = 0  # Накопитель числа токенов во всём корпусе.
    chars = 0  # Накопитель числа символов без маркера конца слова.
    vocabulary = {END_OF_WORD}  # Маркер конца слова входит в исходный алфавит.
    for word in counts:  # Учитываем исходные символы, в том числе в редких словах.
        vocabulary.update(word)  # Каждый символ слова становится отдельным токеном.
    vocabulary.update("".join(pair) for pair in merges)  # Добавляем все выученные токены.
    for word, count in counts.items():  # Включаем также редкие слова, пропущенные при обучении.
        tokens = encode(word, ranks)  # Разбиваем каждый тип слова только один раз.
        tokens_bpe += len(tokens) * count  # Восстанавливаем число токенов по всем появлениям.
        chars += len(word) * count  # Так же считаем исходные символы.
    words = sum(counts.values())  # Число слов с учётом повторов.
    return {  # Собираем отчёт о токенизаторе.
        "num_merges": len(merges),  # Сколько правил выучено.
        "vocab_size": len(vocabulary),  # Сколько токенов в алфавите с учётом слияний.
        "merges": merges,  # Список правил для второй лабораторной.
        "stats": {  # Числа для сравнения разбиения по буквам и по токенам.
            "chars": chars,  # Исходное количество символов.
            "words": words,  # Количество слов.
            "tokens_bpe": tokens_bpe,  # Количество токенов после BPE.
            "tokens_per_word": tokens_bpe / words,  # Средняя длина слова в токенах.
            "compression_vs_chars": chars / tokens_bpe,  # Отношение числа символов к числу токенов.
        },
        "examples": {  # Показываем, как правила разбивают три слова из задания.
            word: encode(word, ranks) for word in ("наполеон", "сказала", "неудовольствие")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)  # Описываем интерфейс скрипта.
    parser.add_argument("--fast", action="store_true", help="200 слияний для быстрой проверки")  # Добавляем флаг.
    args = parser.parse_args()  # Читаем, включён ли быстрый режим.
    words = load_words()  # Получаем нормализованные слова в исходном порядке.
    counts = Counter(words)  # Один раз считаем частоты для обоих отчётов.
    bigram = bigram_report(words, counts)  # Считаем метрики и генерируем тексты.
    bpe = bpe_report(counts, 200 if args.fast else 1500)  # Обучаем и проверяем BPE.
    ARTIFACTS.mkdir(exist_ok=True)  # Создаём папку результатов при первом запуске.
    for name, report in (("bigram.json", bigram), ("bpe.json", bpe)):  # Записываем оба отчёта.
        serialized = json.dumps(report, ensure_ascii=False, indent=2)  # Оставляем кириллицу читаемой.
        (ARTIFACTS / name).write_text(serialized + "\n", encoding="utf-8")  # Сохраняем в UTF-8.


if __name__ == "__main__":  # Выполняем программу только при прямом запуске файла.
    main()  # Запускаем всю лабораторную.
