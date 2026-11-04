"""Обучение маленького трансформера на тексте «Войны и мира»."""

import argparse  # Читаем флаги запуска.
import csv  # Сохраняем кривую обучения в таблицу.
import json  # Читаем правила BPE и записываем результаты.
import math  # Используем квадратный корень и экспоненту.
import sys  # Добавляем корень проекта в путь импорта.
from dataclasses import dataclass  # Группируем параметры двух режимов запуска.
from pathlib import Path  # Строим пути относительно файла.
from time import perf_counter  # Измеряем длительность прогона.

import torch  # Работаем с тензорами и градиентами.
from torch import nn  # Берём базовые слои и класс Module.
from torch.nn import functional as F  # Используем softmax и кросс-энтропию.

HERE = Path(__file__).resolve().parent  # Папка второй работы.
ROOT = HERE.parent  # Корень репозитория.
ARTIFACTS = HERE / "artifacts"  # Папка для результатов второй работы.
BPE = ROOT / "pt01" / "artifacts" / "bpe.json"  # Правила из первой работы.
PROMPT = "князь андрей"  # Общая затравка для всех образцов.
ALPHABET = "-абвгдежзийклмнопрстуфхцчшщъыьэюя"  # Базовые символы после нормализации «ё».
SEED = 42  # Фиксируем начальные веса и выбор окон.
CONTEXT = 128  # Максимум токенов, которые модель видит за один вызов.
WIDTH = 96  # Размер вектора токена.
HEADS = 4  # Количество голов внимания.
LAYERS = 4  # Количество блоков декодера.
FEED_FORWARD = 4 * WIDTH  # Размер скрытого слоя внутри блока.
LEARNING_RATE = 1e-3  # Шаг AdamW.

sys.path.insert(0, str(ROOT))  # Позволяем запустить файл из любой рабочей папки.
from pt01.run import END_OF_WORD, BigramModel, WORD_PATTERN, encode, load_words  # Переиспользуем первую работу.


@dataclass(frozen=True)
class RunSettings:
    """Параметры обучения и оценки, которые различаются между режимами."""

    steps: int  # Число обновлений весов.
    batch: int  # Число окон в одном обновлении.
    log_every: int  # Как часто считаем лосс на проверке.
    sample_steps: tuple[int, ...]  # Когда сохраняем примеры генерации.
    new_tokens: int  # Длина итоговой генерации без затравки.
    eval_words: int  # Размер общего отрывка для двух моделей.


class Tokenizer:
    """Преобразование текста в номера токенов BPE и обратно."""

    def __init__(self, path: Path):
        report = json.loads(path.read_text(encoding="utf-8"))  # Читаем отчёт первой работы.
        merges = [tuple(pair) for pair in report["merges"]]  # Пары нужны как ключи словаря.
        self.ranks = {}  # Номер пары определяет её приоритет.
        for rank, pair in enumerate(merges):  # Обходим правила по порядку обучения.
            self.ranks.setdefault(pair, rank)  # При совпадении сохраняем самый ранний номер.
        symbols = {*ALPHABET, END_OF_WORD}  # Отдельные буквы и маркер конца слова.
        symbols.update("".join(pair) for pair in merges)  # Добавляем токены из слияний.
        self.tokens = sorted(symbols)  # Сортировка делает номера воспроизводимыми.
        self.ids = {token: index for index, token in enumerate(self.tokens)}  # Обратная таблица.
        self.num_merges = len(merges)  # Сохраняем число использованных правил.
        self.word_cache = {}  # Каждое уникальное слово разбираем один раз.

    def encode_words(self, words: list[str]) -> list[int]:
        ids = []  # Сюда собираем непрерывный поток номеров токенов.
        for word in words:  # Порядок слов сохраняется.
            if word not in self.word_cache:  # Для нового слова применяем правила BPE.
                self.word_cache[word] = [self.ids[token] for token in encode(word, self.ranks)]
            ids.extend(self.word_cache[word])  # Добавляем токены слова к потоку.
        return ids  # Возвращаем поток без отдельного номера для пробела.

    def encode_prompt(self, prompt: str) -> list[int]:
        words = WORD_PATTERN.findall(prompt.lower().replace("ё", "е"))  # Нормализуем как корпус.
        if not words:  # Пустую затравку модель обработать не сможет.
            raise ValueError("Затравка должна содержать хотя бы одно русское слово.")
        return self.encode_words(words)  # Используем тот же словарь, что при обучении.

    def decode(self, ids: list[int]) -> str:
        symbols = "".join(self.tokens[index] for index in ids)  # Склеиваем кусочки в одну строку.
        return symbols.replace(END_OF_WORD, " ").strip()  # Восстанавливаем пробелы между словами.


class CausalAttention(nn.Module):
    """Многоголовое внимание, вычисленное через Q, K и V."""

    def __init__(self):
        super().__init__()  # Регистрируем параметры и буферы как часть модели.
        self.head_width = WIDTH // HEADS  # Делим признаки поровну между головами.
        self.query = nn.Linear(WIDTH, WIDTH)  # Q описывает, что текущая позиция ищет.
        self.key = nn.Linear(WIDTH, WIDTH)  # K описывает, по чему позиции сравниваются.
        self.value = nn.Linear(WIDTH, WIDTH)  # V несёт информацию, которую смешиваем.
        self.output = nn.Linear(WIDTH, WIDTH)  # Смешиваем признаки из разных голов.
        future = torch.ones(CONTEXT, CONTEXT, dtype=torch.bool).triu(diagonal=1)
        # True выше диагонали означает позицию из будущего.
        self.register_buffer("future", future, persistent=False)  # Маска переезжает вместе с моделью.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape  # На входе форма B × T × D.
        q = self.query(x).reshape(batch, length, HEADS, self.head_width).transpose(1, 2)
        k = self.key(x).reshape(batch, length, HEADS, self.head_width).transpose(1, 2)
        v = self.value(x).reshape(batch, length, HEADS, self.head_width).transpose(1, 2)
        # Теперь Q, K и V имеют форму B × H × T × (D/H).
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_width)  # Сходство каждой пары позиций.
        scores = scores.masked_fill(self.future[:length, :length], float("-inf"))  # Закрываем будущее.
        weights = F.softmax(scores, dim=-1)  # Нормируем веса по доступным позициям.
        attended = weights @ v  # Смешиваем значения V с рассчитанными весами.
        joined = attended.transpose(1, 2).reshape(batch, length, WIDTH)  # Склеиваем головы обратно.
        return self.output(joined)  # Возвращаем результат для остаточной связи.


class DecoderBlock(nn.Module):
    """Один блок декодера с вниманием и полносвязной частью."""

    def __init__(self):
        super().__init__()  # Инициализируем базовый класс слоя.
        self.attention_norm = nn.LayerNorm(WIDTH)  # Нормируем признаки перед вниманием.
        self.attention = CausalAttention()  # Подключаем собственное внимание.
        self.ff_norm = nn.LayerNorm(WIDTH)  # Нормируем признаки перед полносвязной сетью.
        self.ff = nn.Sequential(  # Применяем преобразования одно за другим.
            nn.Linear(WIDTH, FEED_FORWARD),  # Расширяем вектор в четыре раза.
            nn.GELU(),  # Добавляем нелинейность.
            nn.Linear(FEED_FORWARD, WIDTH),  # Возвращаем исходную ширину.
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))  # Добавляем результат внимания к входу.
        return x + self.ff(self.ff_norm(x))  # Добавляем результат полносвязной сети.


class TinyTransformer(nn.Module):
    """Декодер, предсказывающий следующий токен в каждой позиции."""

    def __init__(self, vocab_size: int):
        super().__init__()  # Инициализируем контейнер модели.
        self.token_embedding = nn.Embedding(vocab_size, WIDTH)  # Номер токена превращаем в вектор.
        self.position_embedding = nn.Embedding(CONTEXT, WIDTH)  # Для позиции тоже храним вектор.
        self.blocks = nn.Sequential(*(DecoderBlock() for _ in range(LAYERS)))  # Четыре разных блока.
        self.norm = nn.LayerNorm(WIDTH)  # Последняя нормализация перед логитами.
        self.head = nn.Linear(WIDTH, vocab_size)  # По одной оценке на каждый токен.

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(ids.size(1), device=ids.device)  # Номера позиций от 0 до T−1.
        x = self.token_embedding(ids) + self.position_embedding(positions)  # Складываем два эмбеддинга.
        x = self.blocks(x)  # Последовательно пропускаем представления через блоки.
        return self.head(self.norm(x))  # Получаем логиты формы B × T × размер словаря.


def window_starts(ids: torch.Tensor, count: int, rng: torch.Generator) -> torch.Tensor:
    limit = ids.numel() - CONTEXT  # Последний токен окна нужен как цель.
    return torch.randint(limit, (count,), generator=rng, device=ids.device)  # Случайные начала окон.


def windows(ids: torch.Tensor, starts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.arange(CONTEXT + 1, device=ids.device)  # Берём 129 последовательных токенов.
    batch = ids[starts[:, None] + offsets]  # Из каждой стартовой позиции строим строку.
    return batch[:, :-1], batch[:, 1:]  # Вход и цели сдвинуты ровно на один токен.


def batch_loss(model: TinyTransformer, data: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    inputs, targets = data  # Отдельно получаем вход и правильные продолжения.
    logits = model(inputs)  # Считаем оценки всех токенов для всех позиций.
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())  # Усредняем по позициям и окнам.


@torch.inference_mode()  # Проверка не меняет веса и не хранит граф градиентов.
def validation_loss(model: TinyTransformer, data: tuple[torch.Tensor, torch.Tensor]) -> float:
    model.eval()  # Переключаем модель в режим оценки.
    return batch_loss(model, data).item()  # Превращаем одно число из тензора в float.


@torch.inference_mode()  # При генерации градиенты также не нужны.
def generate(
    model: TinyTransformer,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float | None = None,
    *,
    rng: torch.Generator,
) -> tuple[str, list[int]]:
    model.eval()  # Используем модель в режиме предсказания.
    device = next(model.parameters()).device  # Создаём вход там же, где лежат веса.
    prompt_ids = tokenizer.encode_prompt(prompt)  # Кодируем стартовый текст.
    ids = prompt_ids.copy()  # Сюда добавляем новые токены.
    for _ in range(max_new_tokens):  # По одному шагу на каждый новый токен.
        context = torch.tensor([ids[-CONTEXT:]], device=device)  # Оставляем хвост доступной длины.
        logits = model(context)[0, -1]  # Берём оценки только после последней позиции.
        if temperature == 0:  # При нулевой температуре выбираем максимум напрямую.
            token = logits.argmax().item()  # Жадный выбор без случайности.
        else:  # При положительной температуре семплируем из распределения.
            probs = F.softmax(logits / temperature, dim=-1)  # Масштабируем логиты и нормируем.
            if top_p is None:  # Без фильтра участвует весь словарь.
                token = torch.multinomial(probs, 1, generator=rng).item()  # Выбор по вероятностям.
            else:  # Оставляем самые вероятные варианты до порога.
                sorted_probs, order = probs.sort(descending=True)  # Сортируем по вероятности.
                previous_mass = F.pad(sorted_probs.cumsum(0)[:-1], (1, 0))  # Масса перед текущим токеном.
                weights = sorted_probs.masked_fill(previous_mass >= top_p, 0)  # Включаем токен, пересёкший порог.
                index = torch.multinomial(weights, 1, generator=rng)  # Выбираем среди оставленных токенов.
                token = order[index].item()  # Возвращаемся к исходному номеру токена.
        ids.append(token)  # Следующий шаг уже увидит новый токен.
    return tokenizer.decode(ids), ids[len(prompt_ids):]  # Текст с затравкой и только новые номера.


def first_repeat(ids: list[int]) -> int | None:
    seen = set()  # Храним четверки, которые уже встречались.
    for start in range(len(ids) - 3):  # Нумеруем начала четверок от нуля.
        group = tuple(ids[start:start + 4])  # Кортеж можно хранить во множестве.
        if group in seen:  # Нашли первый повтор ранее встречавшейся четверки.
            return start  # Возвращаем начало повторной четверки.
        seen.add(group)  # Запоминаем четверку для последующих позиций.
    return None  # Повтор за отведённую длину не обнаружен.


def train(
    model: TinyTransformer, tokenizer: Tokenizer, train_ids: torch.Tensor,
    val_ids: torch.Tensor, settings: RunSettings, sample_rng: torch.Generator,
) -> tuple[list[tuple[int, float, float]], dict, float]:
    device = train_ids.device  # Генераторы и данные должны быть на одном устройстве.
    train_rng = torch.Generator(device=device).manual_seed(SEED + 1)  # Отдельный поток для обучения.
    eval_rng = torch.Generator(device=device).manual_seed(SEED + 2)  # Отдельный поток для проверки.
    fixed_train = windows(train_ids, window_starts(train_ids, settings.batch, eval_rng))  # Лосс на шаге 0.
    fixed_val = windows(val_ids, window_starts(val_ids, 20, eval_rng))  # Те же 20 окон на всех шагах.
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)  # Настраиваем обновление весов.
    started = perf_counter()  # Засекаем время всего цикла.
    curve = [(0, validation_loss(model, fixed_train), validation_loss(model, fixed_val))]
    text, _ = generate(model, tokenizer, PROMPT, 60, 0.8, rng=sample_rng)  # Шум до обучения.
    samples = [{"step": 0, "text": text}]  # Сохраняем начальный образец.
    segment_loss = 0.0  # Сумма лоссов за текущий отрезок.
    model.train()  # Включаем режим обучения.
    for step in range(1, settings.steps + 1):  # Считаем выполненные обновления от единицы.
        starts = window_starts(train_ids, settings.batch, train_rng)  # Новые начала для каждого батча.
        loss = batch_loss(model, windows(train_ids, starts))  # Лосс предсказания следующего токена.
        optimizer.zero_grad(set_to_none=True)  # Очищаем градиенты предыдущего шага.
        loss.backward()  # Считаем градиенты текущего лосса.
        optimizer.step()  # Делаем одно обновление весов.
        segment_loss += loss.item()  # Накапливаем лосс до записи следующей строки.
        if step % settings.log_every == 0:  # Достигли очередной точки кривой.
            mean_train = segment_loss / settings.log_every  # Среднее по шагам отрезка.
            mean_val = validation_loss(model, fixed_val)  # Считаем на фиксированных окнах.
            curve.append((step, mean_train, mean_val))  # Добавляем строку в таблицу.
            print(f"Шаг {step}/{settings.steps}: train={mean_train:.3f}, val={mean_val:.3f}", flush=True)
            segment_loss = 0.0  # Начинаем новый отрезок.
            model.train()  # Возвращаем режим обучения после проверки.
        if step in settings.sample_steps:  # На выбранных шагах генерируем продолжение.
            text, _ = generate(model, tokenizer, PROMPT, 60, 0.8, rng=sample_rng)
            samples.append({"step": step, "text": text})  # Запоминаем образец текущих весов.
            model.train()  # Возвращаем режим обучения после генерации.
    if device.type == "cuda":  # Время GPU считаем после завершения всех операций.
        torch.cuda.synchronize(device)
    minutes = (perf_counter() - started) / 60  # Переводим секунды в минуты.
    return curve, {"prompt": PROMPT, "temperature": 0.8, "samples": samples}, minutes


def generation_report(model: TinyTransformer, tokenizer: Tokenizer, length: int,
                      rng: torch.Generator) -> dict:
    modes = (("greedy", 0.0, None), ("t0.7", 0.7, None), ("t1.5", 1.5, None), ("top_p0.9", 1.0, 0.9))
    runs = []  # Сюда сложим результаты четырёх режимов.
    for name, temperature, top_p in modes:  # Меняем только способ выбора нового токена.
        text, ids = generate(model, tokenizer, PROMPT, length, temperature, top_p, rng=rng)
        runs.append({  # Записываем параметры, текст и проверяемые номера токенов.
            "name": name, "temperature": temperature, "top_p": top_p,
            "text": text, "ids": ids, "n_tokens": len(ids),
            "loop_start": first_repeat(ids) if name == "greedy" else None,
        })
    return {"model": "tiny", "prompt": PROMPT, "max_new_tokens": length, "runs": runs}


@torch.inference_mode()  # Для сравнения нужен только прямой проход.
def transformer_nats(model: TinyTransformer, ids: torch.Tensor, first_target: int) -> float:
    """Оценить каждый токен ровно один раз, оставляя слева контекст из отрывка."""
    model.eval()  # Переключаемся в режим оценки.
    total = 0.0  # Сумма минус логарифмов вероятностей целевых токенов.
    for start in range(first_target, len(ids), CONTEXT // 2):  # Оцениваем по половине окна за вызов.
        end = min(start + CONTEXT // 2, len(ids))  # Последний блок может быть короче.
        left = max(0, end - CONTEXT - 1)  # Оставляем как можно больше предыдущих токенов.
        logits = model(ids[None, left:end - 1])[0]  # Вход заканчивается перед последней целью.
        scored = logits[start - left - 1:]  # Берём только позиции для новых целей.
        total += F.cross_entropy(scored, ids[start:end], reduction="sum").item()  # Сумма по целям.
    return total  # Возвращаем общий результат для нормировки по словам.


def eval_report(model: TinyTransformer, tokenizer: Tokenizer, train_words: list[str],
                words: list[str], device: torch.device) -> dict:
    def metrics(total: float, tokens: int) -> dict:
        per_word = total / len(words)  # Один знаменатель для обеих моделей.
        return {"tokens": tokens, "nats_total": total, "nats_per_word": per_word,
                "ppl_per_word": math.exp(per_word)}

    bigram = BigramModel()  # Создаём ту же модель, что в первой работе.
    bigram.fit(train_words)  # Обучаем только на первых 90 % слов.
    alpha = 0.01  # Используем указанное в задании сглаживание.
    bigram_metrics = metrics(-bigram.logprob(words, alpha), len(words) - 1)  # Первый токен — контекст.
    bigram_metrics["alpha"] = alpha  # Сохраняем параметр оценки.
    ids = torch.tensor(tokenizer.encode_words(words), device=device)  # Кодируем тот же отрывок.
    first_target = len(tokenizer.encode_words(words[:1]))  # Первое слово даём обеим моделям как контекст.
    tiny_metrics = metrics(transformer_nats(model, ids, first_target), len(ids) - first_target)
    return {"words": len(words), "bigram": bigram_metrics, "tiny": tiny_metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)  # Создаём интерфейс командной строки.
    parser.add_argument("--fast", action="store_true", help="200 шагов для быстрой проверки")
    parser.add_argument("--bpe", type=Path, default=BPE, help="путь к JSON с правилами BPE")
    args = parser.parse_args()  # Читаем настройки запуска.
    settings = (RunSettings(200, 16, 25, (50, 100, 200), 40, 300) if args.fast
                else RunSettings(2000, 32, 100, (100, 500, 2000), 80, 2000))
    torch.manual_seed(SEED)  # Фиксируем начальные веса.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Выбираем доступное устройство.
    if device.type == "cpu":  # Ограничиваем накладные расходы на маленьких матрицах.
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    tokenizer = Tokenizer(args.bpe)  # Читаем правила из первой работы.
    words = load_words()  # Получаем слова с той же нормализацией.
    split = len(words) * 9 // 10  # Граница совпадает с первой работой.
    train_words, val_words = words[:split], words[split:]  # Делим до преобразования в BPE-токены.
    train_ids = torch.tensor(tokenizer.encode_words(train_words), device=device)  # Поток обучения.
    val_ids = torch.tensor(tokenizer.encode_words(val_words), device=device)  # Отложенный поток.
    model = TinyTransformer(len(tokenizer.tokens)).to(device)  # Создаём модель нужного словаря.
    sample_rng = torch.Generator(device=device).manual_seed(SEED + 3)  # Случайность промежуточных образцов.
    curve, samples, minutes = train(model, tokenizer, train_ids, val_ids, settings, sample_rng)
    final_rng = torch.Generator(device=device).manual_seed(SEED + 4)  # Случайность финальных образцов.
    generation = generation_report(model, tokenizer, settings.new_tokens, final_rng)
    evaluation = eval_report(model, tokenizer, train_words, val_words[:settings.eval_words], device)
    config = {  # Фиксируем устройство, модель, данные и параметры запуска.
        "vocab_size": len(tokenizer.tokens), "d_model": WIDTH, "n_layers": LAYERS,
        "n_heads": HEADS, "d_ff": FEED_FORWARD, "context": CONTEXT,
        "n_params": sum(parameter.numel() for parameter in model.parameters()),
        "steps": settings.steps, "batch": settings.batch, "lr": LEARNING_RATE, "seed": SEED,
        "train_tokens": len(train_ids), "val_tokens": len(val_ids),
        "bpe_merges": tokenizer.num_merges, "train_minutes": minutes, "device": str(device),
    }
    ARTIFACTS.mkdir(exist_ok=True)  # Создаём папку только для результатов работы.
    reports = {"tiny_config": config, "samples": samples, "generation": generation, "eval": evaluation}
    for name, report in reports.items():  # Записываем четыре JSON по схеме задания.
        serialized = json.dumps(report, ensure_ascii=False, indent=2)  # Сохраняем кириллицу.
        (ARTIFACTS / f"{name}.json").write_text(serialized + "\n", encoding="utf-8")
    with (ARTIFACTS / "train_curve.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)  # Создаём запись таблицы в CSV.
        writer.writerow(("step", "train_loss", "val_loss"))  # Сначала пишем заголовок.
        writer.writerows(curve)  # Затем записываем начальную точку и замеры обучения.


if __name__ == "__main__":  # Выполняем код при прямом запуске файла.
    main()  # Запускаем обучение, генерацию, сравнение и запись результатов.
