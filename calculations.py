"""Расчётная модель. Суммы — млрд ₽, ставки — доли единицы."""
import numpy as np
import pandas as pd

DEALS = {
    'Уралмет': dict(volume=20., months=36, retail=1.5, institutions=6., limit=8., sales=.4, fee=.0025, pd=.004, rw=.65, mode='КС + спред', coupon=.018),
    'Нефтегаз Восток': dict(volume=15., months=36, retail=1., institutions=5., limit=30., sales=.5, fee=.0015, pd=.002, rw=.65, mode='КС + спред', coupon=.014),
    'Аурум Майнинг': dict(volume=10., months=24, retail=1., institutions=3., limit=4., sales=.3, fee=.003, pd=.008, rw=1., mode='КС + спред', coupon=.024),
    'Город N': dict(volume=10., months=60, retail=.5, institutions=4., limit=3., sales=.2, fee=.002, pd=.003, rw=.2, mode='Фиксированный купон', coupon=.155),
}

RULES = dict(tax=.25, lgd=.45, capital_ratio=.12, resale_rw=1.2,
             funding_spread=.002, bank_share=.5, institution_rebate=.9,
             retail_income=.01, secondary_income=.0054,
             irr_min=.30, roe_min=.265, key_early=.14, key_late=.135,
             key_2028=.12, key_later=.11, start='2026-12-01', tolerance=.000001)




def distribute(deal):
    """Приоритет: физлица, институционалы, банк в пределах лимита."""
    retail = min(deal['retail'], deal['volume'])
    institutions = min(deal['institutions'], deal['volume'] - retail)
    available = min(deal['limit'], deal['volume'] - retail - institutions)
    return retail, institutions, max(available, 0.)


def _prepare(deal, rules):
    """Общие для всех проверяемых покупок массивы создаются один раз."""
    n = int(deal['months'])
    months = np.arange(1, n + 1)
    # start — месяц размещения (t=0, условно конец месяца).
    # Первый полный период начисления — следующий календарный месяц.
    first_period = pd.Timestamp(rules['start']) + pd.offsets.MonthBegin(1)
    dates = pd.date_range(first_period, periods=n, freq='MS')
    key = np.select([dates < '2027-07-01', dates < '2028-01-01', dates < '2029-01-01'],
                    [rules['key_early'], rules['key_late'], rules['key_2028']], default=rules['key_later'])
    funding = key + rules['funding_spread']
    coupon = key + deal['coupon'] if deal['mode'] == 'КС + спред' else np.full(n, deal['coupon'])
    return n, months, dates, funding, coupon, key


def ledger(deal, rules, bank, *, _prepared=None, _with_frame=True):
    """Векторный помесячный расчёт без округления промежуточных чисел."""
    retail, institutions, available = distribute(deal)
    if not 0 <= bank <= available + 1e-10:
        raise ValueError('Покупка банка превышает остаток выпуска или лимит.')
    n, months, dates, funding, coupon, key = _prepared or _prepare(deal, rules)
    resale = min(bank, deal['sales'] * (n - 1))
    hold = bank - resale
    # В конце первого месяца продаж нет; в конце второго — первая продажа.
    sold_before = np.minimum(resale, np.maximum(months - 2, 0) * deal['sales'])
    resale_open = np.maximum(resale - sold_before, 0.)
    sold = np.where(months >= 2, np.minimum(resale_open, deal['sales']), 0.)
    position = resale_open + hold
    capital = (resale_open * rules['resale_rw'] + hold * deal['rw']) * rules['capital_ratio']
    closing = np.maximum(resale_open - sold, 0.) + hold
    redemption = np.zeros(n)
    redemption[-1] = closing[-1]
    closing[-1] = 0.
    next_capital = np.r_[capital[1:], 0.]
    placement = np.zeros(n)
    placement[0] = ((retail + institutions + bank) * deal['fee'] * rules['bank_share']
                    - institutions * deal['fee'] * rules['bank_share'] * rules['institution_rebate']
                    + retail * rules['retail_income'])
    coupon_income = position * coupon / 12
    funding_cost = position * funding / 12
    losses = position * deal['pd'] * rules['lgd'] / 12
    capital_income = capital * funding / 12
    secondary = sold * rules['secondary_income']
    before_tax = coupon_income - funding_cost - losses + capital_income + placement + secondary
    tax = np.maximum(before_tax, 0.) * rules['tax']
    net = before_tax - tax
    cashflows = np.r_[-capital[0], net + capital - next_capital]
    frame = None
    if _with_frame:
        frame = pd.DataFrame({'Месяц': months, 'Дата': dates,
                              'Дата денежного потока': dates + pd.offsets.MonthEnd(0),
                              'Ключевая ставка': key, 'Ставка купона': coupon,
                              'Ставка фондирования': funding, 'Остаток на начало': position,
                              'Продано': sold, 'Погашено': redemption, 'Остаток на конец': closing,
                              'Капитал на начало': capital, 'Купонный доход': coupon_income,
                              'Фондирование': funding_cost, 'Ожидаемые потери': losses,
                              'Доход на капитал': capital_income, 'Доход от размещения': placement,
                              'Доход от перепродажи': secondary, 'Прибыль до налога': before_tax,
                              'Налог': tax, 'Чистая прибыль': net, 'Поток на капитал': cashflows[1:]})
    return dict(frame=frame, pre_tax=before_tax, cf=cashflows, profit=float(net.sum()), exposure=float(capital.sum()/12),
                retail=retail, institutions=institutions, bank=bank, resale=resale, hold=hold,
                unused=deal['volume']-retail-institutions-bank)


def sign_changes(cf):
    # Считаем значимые смены знака, пропуская нулевые потоки.
    nonzero = np.asarray(cf)[np.abs(cf) > 1e-13]
    return int(np.count_nonzero(np.diff(np.sign(nonzero))))


def annual_irr(cf):
    """Единственная IRR: бинарный поиск в логарифме месячного множителя."""
    if cf[0] >= 0 or sign_changes(cf) != 1:
        return np.nan
    cf = np.asarray(cf)[:np.flatnonzero(np.abs(cf) > 1e-13)[-1]+1]
    t = np.arange(len(cf))
    def npv_at_log_rate(x):
        weights = -x*t
        # Положительный масштаб не меняет знак NPV и защищает от переполнения.
        return float(np.dot(cf, np.exp(weights - weights.max())))
    left, right = -30., 30.
    if npv_at_log_rate(left) <= 0 or npv_at_log_rate(right) >= 0:
        return np.nan
    for _ in range(110):
        middle = (left+right)/2
        if npv_at_log_rate(middle) > 0:
            left = middle
        else:
            right = middle
    return float(np.expm1(12*(left+right)/2))


def summarize(result, rules):
    result = result.copy()
    result['irr'] = annual_irr(result['cf'])
    result['roe'] = result['profit']/result['exposure'] if result['exposure'] > 0 else np.nan
    result['passed'] = (None if result['exposure'] == 0 else bool(result['bank'] > 0 and np.isfinite(result['irr'])
                            and result['irr'] >= rules['irr_min']-1e-10
                            and result['roe'] >= rules['roe_min']-1e-10))
    return result




def recommend(deal, rules):
    """Ищем прибыльный допустимый объём без предположения о глобальной монотонности.

    Между границами месячных продаж денежные потоки линейны по покупке банка.
    Дополнительно разделяем интервалы в точках смены налогового режима и знаков CF.
    На каждом таком участке ограничения ROE и NPV при пороговой IRR — линейные.
    Проверяем допустимые границы каждого участка и выбираем наибольшую прибыль.
    """
    deal, rules = validate_inputs(deal, rules)
    _, _, maximum = distribute(deal)
    prepared = _prepare(deal, rules)
    zero = summarize(ledger(deal, rules, 0., _prepared=prepared, _with_frame=False), rules)
    if maximum == 0:
        zero['status_code'] = 'no_capacity'
        reason = 'выпуск полностью распределён инвесторам' if zero['unused'] <= 1e-12 else 'свободный лимит банка равен нулю'
        zero['status'] = f'Без балансовой позиции: {reason}. Прибыль от размещения учтена; IRR и ROE неприменимы.'
        zero['frame'] = ledger(deal, rules, 0., _prepared=prepared)['frame']
        return zero
    cache = {}
    def evaluate(b):
        b = float(np.clip(b, 0., maximum))
        if b not in cache:
            cache[b] = ledger(deal, rules, b, _prepared=prepared, _with_frame=False)
        return cache[b]
    points = {0., maximum}
    if deal['sales'] > 0:
        points.update(k*deal['sales'] for k in range(1, deal['months']) if k*deal['sales'] < maximum)

    def add_zero_crossings(points, getter):
        additions = []
        ordered = sorted(points)
        for a, b in zip(ordered[:-1], ordered[1:]):
            ya, yb = np.asarray(getter(evaluate(a))), np.asarray(getter(evaluate(b)))
            for index in np.flatnonzero(ya*yb < 0):
                root = a + (b-a)*(-ya[index])/(yb[index]-ya[index])
                if a < root < b:
                    additions.append(float(root))
        return points | set(additions)

    points = add_zero_crossings(points, lambda r: r['pre_tax'])
    points = add_zero_crossings(points, lambda r: r['cf'])
    discount = (1+rules['irr_min']) ** (-np.arange(deal['months']+1)/12)
    def constraints(r):
        return np.array([np.dot(r['cf'], discount), r['profit']-rules['roe_min']*r['exposure']])

    candidates = set(points)
    unsupported = False
    ordered = sorted(points)
    for a, b in zip(ordered[:-1], ordered[1:]):
        # При нескольких сменах знака возможны несколько IRR; не выдаём такую
        # покупку как прошедшую порог без отдельного определения метода.
        changes = sign_changes(evaluate((a+b)/2)['cf'])
        if changes != 1:
            unsupported |= changes > 1
            continue
        left, right = a, b
        ca, cb = constraints(evaluate(a)), constraints(evaluate(b))
        for ya, yb in zip(ca, cb):
            if ya < 0 and yb < 0:
                left, right = 1., 0.
                break
            if ya < 0 <= yb:
                left = max(left, a+(b-a)*(-ya)/(yb-ya))
            elif ya >= 0 > yb:
                right = min(right, a+(b-a)*ya/(ya-yb))
        if left <= right:
            # Чуть отступаем внутрь, чтобы численная ошибка не нарушила порог.
            gap = right-left
            pad = min(rules['tolerance']/10, gap/4)
            candidates.update([left+pad, right-pad])
    # Сначала проверяем самые прибыльные варианты. IRR нужна только до
    # первого допустимого: все оставшиеся варианты уже не выгоднее него.
    valid = []
    ordered_candidates = sorted((evaluate(b) for b in candidates if b > 1e-12),
                                key=lambda r: r['profit'], reverse=True)
    for candidate in ordered_candidates:
        # Дешёвая проверка ROE использует тот же допуск, что summarize().
        if candidate['exposure'] <= 0:
            continue
        if candidate['profit']/candidate['exposure'] < rules['roe_min']-1e-10:
            continue
        result = summarize(candidate, rules)
        if result['passed']:
            valid.append(result)
            break
    best = max([zero]+valid, key=lambda r: r['profit'])
    if unsupported:
        raise ValueError('В этой конфигурации встречаются потоки с неоднозначной IRR. Автоматическая рекомендация остановлена; проверьте ставки и методику.')
    if best['bank'] == 0 and not valid:
        best['status_code'] = 'no_feasible_purchase'
        best['status'] = 'Допустимая положительная покупка банка не найдена: пороги IRR/ROE не выполнены. Показано размещение инвесторам; прибыль учтена, IRR и ROE неприменимы.'
    elif best['bank'] == 0:
        best['status_code'] = 'zero_more_profitable'
        best['status'] = 'Допустимая покупка существует, но размещение без балансовой позиции даёт не меньшую прибыль. При равной прибыли выбираем нулевую покупку. IRR и ROE неприменимы.'
    else:
        best['status_code'] = 'approved'
        best['status'] = 'Оба порога выполнены.'
    best['frame'] = ledger(deal, rules, best['bank'], _prepared=prepared)['frame']
    return best


def validate_inputs(deal, rules):
    """Валидация общая для сайта, ноутбука и прямого вызова модели."""
    deal, rules = dict(deal), dict(rules)
    for key in DEALS['Уралмет']:
        if key not in deal:
            raise ValueError(f'Не задан параметр сделки: {key}.')
        if key != 'mode':
            value = deal[key]
            if not isinstance(value, (int, float, np.number)) or not np.isfinite(value) or value < 0:
                raise ValueError(f'{key}: требуется конечное неотрицательное число.')
    if deal['months'] != int(deal['months']) or not 1 <= deal['months'] <= 600:
        raise ValueError('Срок должен быть целым числом от 1 до 600 месяцев.')
    deal['months'] = int(deal['months'])
    if deal['mode'] not in ['КС + спред', 'Фиксированный купон']:
        raise ValueError('Неизвестный тип купона.')
    if deal['pd'] > 1:
        raise ValueError('PD должна быть от 0 до 100%.')
    for key in RULES:
        if key not in rules:
            raise ValueError(f'Не задано правило банка: {key}.')
        if key != 'start':
            value = rules[key]
            if not isinstance(value, (int, float, np.number)) or not np.isfinite(value) or value < 0:
                raise ValueError(f'{key}: требуется конечное неотрицательное число.')
    for key in ['tax', 'lgd', 'capital_ratio', 'bank_share', 'institution_rebate']:
        if rules[key] > 1:
            raise ValueError(f'{key}: значение должно быть от 0 до 100%.')
    if rules['capital_ratio'] <= 0 or rules['tolerance'] <= 0:
        raise ValueError('Норматив капитала и точность подбора должны быть больше нуля.')
    try:
        start = pd.Timestamp(rules['start'])
        if pd.isna(start) or start.day != 1 or start.tzinfo is not None or start != start.normalize():
            raise ValueError()
        pd.date_range(start + pd.offsets.MonthBegin(1), periods=deal['months'], freq='MS')
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError('Месяц размещения: укажите первое число месяца, например 2026-12-01, без времени и часового пояса.') from error
    if start < pd.Timestamp('2026-12-01') or start > pd.Timestamp('2030-12-01'):
        raise ValueError('Месяц размещения должен быть с декабря 2026 по декабрь 2030 года. Для более ранних дат нет данных ключевой ставки.')
    rules['start'] = start.strftime('%Y-%m-%d')
    return deal, rules


def demand_scenario(deal, mode='groups', retail_change=0., institutions_change=0.,
                    volume_change=0., retail_share=50.):
    """Новый спрос, затем recommend заново оптимизирует покупку.

    groups: независимые изменения спроса групп относительно их текущего спроса.
    volume: общий спрос = выпуск * (1 + X/100); долю физлиц задаёт пользователь.
    Спрос может превосходить выпуск, фактическое размещение ограничено выпуском.
    """
    changed = dict(deal)
    if mode == 'groups':
        for v in [retail_change, institutions_change]:
            if not np.isfinite(v) or v < -100:
                raise ValueError('Изменение спроса должно быть не ниже −100%.')
        changed['retail'] *= 1 + retail_change / 100
        changed['institutions'] *= 1 + institutions_change / 100
    elif mode == 'volume':
        if not np.isfinite(volume_change) or volume_change < -100:
            raise ValueError('Изменение к выпуску должно быть не ниже −100%.')
        if not np.isfinite(retail_share) or not 0 <= retail_share <= 100:
            raise ValueError('Доля физлиц должна быть от 0 до 100%.')
        total = changed['volume'] * (1 + volume_change / 100)
        changed['retail'] = total * retail_share / 100
        changed['institutions'] = total - changed['retail']
    else:
        raise ValueError('Неизвестный режим сценария.')
    if not np.isfinite(changed['retail']) or not np.isfinite(changed['institutions']):
        raise ValueError('Спрос слишком велик: результат не является конечным числом.')
    return changed


def metric_text(result, name):
    if result['exposure'] == 0:
        return 'Неприменимо'
    value = result[name]
    return f'{value:.4%}' if np.isfinite(value) else 'Не определена однозначно'


def allocation_table(result):
    return pd.DataFrame({'Канал': ['Физлицам на размещении', 'Институционалам',
        'Банку на перепродажу', 'Банку до погашения', 'Объём вне участия банка'],
        'Объём, млрд ₽': [result[k] for k in ['retail', 'institutions', 'resale', 'hold', 'unused']]})


def comparison_row(deal, result):
    return {'Спрос физлиц, млрд ₽': deal['retail'], 'Спрос институционалов, млрд ₽': deal['institutions'],
        'Суммарный спрос / выпуск': f"{(deal['retail']+deal['institutions'])/deal['volume']:.2%}" if deal['volume'] else 'Неприменимо',
        **dict(zip(allocation_table(result)['Канал'], allocation_table(result)['Объём, млрд ₽'])),
        'Прибыль после налога, млн ₽': result['profit']*1000,
        'IRR': metric_text(result, 'irr'), 'ROE': metric_text(result, 'roe'), 'Статус': result['status']}


def baseline_table(rules=None):
    rules = RULES if rules is None else rules
    rows = []
    for name, deal in DEALS.items():
        result = recommend(deal, rules)
        rows.append({'Компания': name, **comparison_row(deal, result),
                     'Банку всего, млрд ₽': result['bank'],
                     'Проверка порогов': 'Выполнены' if result['passed'] is True else 'Неприменимо'})
    return pd.DataFrame(rows)


METHOD = r"""
**Цель:** максимальная прибыль банка после налога при порядке размещения:
физлица → институционалы → покупка банка. Внешний спрос используется первым.
Оптимизация выполняется при заданном приоритете каналов.

**Календарь:** исходное размещение — декабрь 2026 (t=0), первый полный месяц — январь 2027.
Для другой даты расчёты начинаются со следующего месяца. Потоки — в конце месяца,
комиссии размещения — в первом месяце, перепродажа по номиналу — со второго.
Остаток погашается в конце срока.

**P&L:** купон, фондирование (КС + 0,2 п.п.), ожидаемые потери (PD × LGD)
и капитал считаются по начальному остатку месяца; годовые ставки делятся на 12.
По умолчанию LGD = 45%, налог = 25%; налог начисляется только на положительную
месячную прибыль. Операционные и IT-расходы не учитываются.
Портфель на перепродажу ограничен заданным темпом, остальное выделяется до погашения.

**Доход на капитал** включён в месячную прибыль:

$$Income_{capital,t}=K_t\cdot\frac{r_{fund,t}}{12}$$

Здесь $K_t$ — капитал на начало месяца, $r_{fund,t}$ — годовая ставка фондирования.

**IRR:** доходность совокупных денежных потоков сделки на задействованный капитал:

$$CF_0=-K_1,\qquad CF_t=Profit_t+K_t-K_{t+1}$$

$Profit_t$ — чистая прибыль всей сделки; после последнего месяца $K_{T+1}=0$.
Годовая IRR = $(1+IRR_{month})^{12}-1$.

**ROE:** $\sum_t Profit_t/(\sum_t K_t/12)$ — чистая прибыль относительно
капитала с учётом времени его использования. По умолчанию пороги IRR ≥ 30%
и ROE ≥ 26,5% проверяются для балансовых операций. При нулевом капитале обе
метрики неприменимы, прибыль от размещения сохраняется.

**Комиссии:** со всего объёма, проходящего через банк, включая собственную покупку;
ребейт институционалам вычитается. Комиссии размещения входят в доход первого месяца,
доход от перепродажи — в месяц продажи.

**Оптимизатор:** исследует участки между изменениями продаж, налогов и знаков потоков,
проверяет лимит и пороги, выбирает максимальную прибыль. При равной прибыли
предпочитает нулевую позицию. При неоднозначной IRR расчёт останавливается с пояснением.

**Сценарий:** суммарный спрос = объём выпуска × (1 + X/100).
Долю физлиц задаёт пользователь; остаток идёт институционалам.
Темп перепродажи задаётся отдельно; покупка банка оптимизируется заново.
«Объём вне участия банка» — часть выпуска, которую наш банк не размещает и не покупает.
"""
