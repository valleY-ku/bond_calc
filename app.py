"""Веб-приложение. Запуск: python -m streamlit run app.py"""
import json
import pandas as pd
import streamlit as st
from calculations import (DEALS, RULES, METHOD, recommend, validate_inputs,
                   demand_scenario, metric_text, allocation_table,
                   comparison_row, baseline_table)

st.set_page_config(page_title='Калькулятор размещения облигаций', page_icon='📊', layout='wide')
st.title('Калькулятор размещения облигаций')
st.caption('Максимизация прибыли после налога при приоритетном использовании внешнего спроса.')

DEAL_LABELS = {
    'volume': 'Объём выпуска, млрд ₽', 'months': 'Срок, месяцев',
    'retail': 'Спрос физлиц, млрд ₽', 'institutions': 'Спрос институционалов, млрд ₽',
    'limit': 'Свободный лимит банка, млрд ₽', 'sales': 'Перепродажа, млрд ₽/месяц',
    'fee': 'Комиссия организатора, %', 'pd': 'PD в год, %', 'rw': 'Риск-вес заёмщика, %',
}
RULE_LABELS = {
    'irr_min': 'Минимальная IRR, %', 'roe_min': 'Минимальный ROE, %',
    'tax': 'Налог, %', 'lgd': 'LGD, %', 'capital_ratio': 'Норматив капитала, %',
    'resale_rw': 'Риск-вес перепродажи, %', 'funding_spread': 'Спред фондирования, п.п.',
    'bank_share': 'Доля комиссии банку, %', 'institution_rebate': 'Возврат комиссии институционалам, %',
    'retail_income': 'Доход от физлиц на размещении, %', 'secondary_income': 'Доход от вторичной продажи, %',
    'key_early': 'КС до июля 2027, %', 'key_late': 'КС июль–декабрь 2027, %',
    'key_2028': 'КС в 2028, %', 'key_later': 'КС с 2029, %',
}
PERCENT_DEAL = {'fee', 'pd', 'rw', 'coupon'}


def reset_deal():
    d = DEALS[st.session_state['company']]
    for k, v in d.items():
        st.session_state['d_'+k] = v*100 if k in PERCENT_DEAL else v
    total = d['retail'] + d['institutions']
    st.session_state['sc_share'] = d['retail']/total*100 if total else 0.
    for k in ['last_result', 'last_scenario']:
        st.session_state.pop(k, None)


def reset_all():
    """Полный возврат к исходным значениям ТЗ; выбранная компания сохраняется."""
    for k, v in RULES.items():
        st.session_state['r_'+k] = v if k in ['start', 'tolerance'] else v*100
    st.session_state['sc_volume'] = -20.
    st.session_state.pop('baseline', None)
    reset_deal()


if 'company' not in st.session_state:
    st.session_state['company'] = next(iter(DEALS))
    reset_deal()
for k, v in RULES.items():
    st.session_state.setdefault('r_'+k, v if k in ['start', 'tolerance'] else v*100)
st.session_state.setdefault('sc_volume', -20.)
st.selectbox('Компания', list(DEALS), key='company', on_change=reset_deal)
st.button('Вернуть исходные параметры', on_click=reset_all,
          help='Сбросить все изменения к значениям тестового задания. Выбранная компания сохраняется.')
calc_tab, scenario_tab, baseline_tab, method_tab = st.tabs(
    ['Калькулятор', 'Сценарии спроса', 'Четыре базовые сделки', 'Методика'])

with calc_tab:
    columns = st.columns(2)
    for i, k in enumerate(['volume', 'months', 'retail', 'institutions', 'limit', 'sales']):
        with columns[i % 2]:
            if k == 'months':
                st.number_input(DEAL_LABELS[k], min_value=1, max_value=600, step=1, key='d_'+k)
            else:
                st.number_input(DEAL_LABELS[k], min_value=0., step=0.1, format='%.6f', key='d_'+k)
    with st.expander('Финансовые параметры сделки'):
        for k in ['fee', 'pd', 'rw']:
            st.number_input(DEAL_LABELS[k], min_value=0., step=0.01, format='%.4f', key='d_'+k)
        mode = st.selectbox('Тип купона', ['КС + спред', 'Фиксированный купон'], key='d_mode')
        st.number_input('Спред к КС, п.п.' if mode == 'КС + спред' else 'Купон, % годовых',
                        min_value=0., step=0.1, key='d_coupon')
    with st.expander('Правила банка, календарь и ключевая ставка'):
        cols = st.columns(2)
        for i, (k, label) in enumerate(RULE_LABELS.items()):
            with cols[i % 2]:
                st.number_input(label, min_value=0., step=0.01, format='%.4f', key='r_'+k)
        placement_months = pd.date_range('2026-12-01', '2030-12-01', freq='MS').strftime('%Y-%m-%d').tolist()
        st.selectbox('Месяц размещения', placement_months, key='r_start',
                     format_func=lambda value: pd.Timestamp(value).strftime('%m.%Y'),
                     help='Доступно с декабря 2026 года. Первый расчётный месяц — следующий после размещения.')
        st.number_input('Точность подбора, млрд ₽', min_value=1e-9, max_value=1.,
                        step=0.000001, format='%.9f', key='r_tolerance')


def current_inputs():
    d = {k: st.session_state['d_'+k] for k in DEALS['Уралмет']}
    for k in PERCENT_DEAL:
        d[k] /= 100
    rules = {k: st.session_state['r_'+k] for k in RULES}
    for k in RULE_LABELS:
        rules[k] /= 100
    return validate_inputs(d, rules)


def signature(d, r):
    return json.dumps([st.session_state['company'], d, r], sort_keys=True)


def show_result(result):
    cols = st.columns([1, 1, 1])
    cols[0].metric('Прибыль после налога, млн ₽', f"{result['profit']*1000:,.2f}")
    cols[1].metric('IRR', metric_text(result, 'irr'))
    cols[2].metric('ROE', metric_text(result, 'roe'))
    if result['passed'] is True:
        st.success(result['status'])
    elif result['status_code'] == 'no_feasible_purchase':
        st.warning(result['status'])
    else:
        st.info(result['status'])
    st.dataframe(allocation_table(result), hide_index=True, width='stretch')
    with st.expander('Помесячные денежные потоки'):
        st.dataframe(result['frame'], hide_index=True)
        st.download_button('Скачать денежные потоки CSV',
            result['frame'].to_csv(index=False).encode('utf-8-sig'), 'cashflows.csv', 'text/csv')


try:
    deal, rules = current_inputs()
    input_error = None
    sig = signature(deal, rules)
except (ValueError, OverflowError) as error:
    input_error = str(error)
    sig = None

with calc_tab:
    if input_error:
        st.error(input_error)
    else:
        first = pd.Timestamp(rules['start']) + pd.offsets.MonthBegin(1)
        last = first + pd.offsets.MonthBegin(deal['months']-1)
        st.caption(f'Полные расчётные месяцы: {first:%m.%Y}–{last:%m.%Y}. '
                   f"Пороги: IRR ≥ {rules['irr_min']:.2%}; ROE ≥ {rules['roe_min']:.2%}.")
    if st.button('Рассчитать', type='primary', disabled=bool(input_error)):
        st.session_state.pop('last_result', None)
        try:
            st.session_state['last_result'] = (sig, recommend(deal, rules))
        except (ValueError, OverflowError) as error:
            st.error(f'Расчёт остановлен: {error}')
    saved = st.session_state.get('last_result')
    if saved and saved[0] == sig and sig is not None:
        show_result(saved[1])
    elif saved:
        st.info('Параметры изменены. Нажмите «Рассчитать», чтобы получить актуальный результат.')

with scenario_tab:
    st.caption('База — текущие параметры вкладки «Калькулятор». В каждом сценарии покупка банка оптимизируется заново.')
    volume_change = st.number_input('Суммарный спрос ниже/выше выпуска, %', min_value=-100., step=5., key='sc_volume',
        help='−20% означает спрос 80% выпуска; +20% — спрос 120% выпуска.')
    share = st.number_input('Доля физлиц в суммарном спросе, %', min_value=0., max_value=100., step=1., key='sc_share')
    st.caption(f'Доля институционалов: {100-share:.2f}%. Начальная доля физлиц взята из базового спроса компании.')
    scenario_args = dict(mode='volume', volume_change=volume_change, retail_share=share)
    scenario_sig = json.dumps([sig, scenario_args], sort_keys=True)
    if not input_error:
        try:
            preview = demand_scenario(deal, **scenario_args)
            st.caption(f"Спрос в сценарии: физлица {preview['retail']:.4f}, институционалы {preview['institutions']:.4f} млрд ₽. Темп перепродажи {deal['sales']:.4f} млрд ₽/мес.")
        except ValueError as error:
            st.error(str(error))
    else:
        st.error(input_error)
    if st.button('Сравнить сценарий', disabled=bool(input_error)):
        st.session_state.pop('last_scenario', None)
        try:
            changed = demand_scenario(deal, **scenario_args)
            base_result, changed_result = recommend(deal, rules), recommend(changed, rules)
            table = pd.DataFrame({'База': comparison_row(deal, base_result),
                                  'Сценарий': comparison_row(changed, changed_result)})
            delta = (changed_result['profit']-base_result['profit'])*1000
            st.session_state['last_scenario'] = (scenario_sig, table, delta)
        except (ValueError, OverflowError) as error:
            st.error(f'Расчёт остановлен: {error}')
    saved = st.session_state.get('last_scenario')
    if saved and saved[0] == scenario_sig and sig is not None:
        table = saved[1].map(lambda x: f'{x:,.6f}' if isinstance(x, (int, float)) else str(x))
        st.dataframe(table, width='stretch')
        st.write(f'Изменение прибыли: {saved[2]:+.2f} млн ₽')
    elif saved:
        st.info('Параметры изменены. Нажмите «Сравнить сценарий» для обновления.')

with baseline_tab:
    st.caption('Четыре исходные сделки и исходные правила ТЗ. Изменения на вкладке «Калькулятор» здесь не применяются.')
    if st.button('Пересчитать четыре базовые сделки'):
        st.session_state['baseline'] = baseline_table()
    if 'baseline' in st.session_state:
        st.dataframe(st.session_state['baseline'], hide_index=True)
        st.download_button('Скачать базовые результаты CSV',
            st.session_state['baseline'].to_csv(index=False).encode('utf-8-sig'), 'base_results.csv', 'text/csv')

with method_tab:
    st.markdown(METHOD)
