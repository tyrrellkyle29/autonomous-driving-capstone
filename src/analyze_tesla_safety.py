"""Analyze the supplied Tesla fatal-accident case records, preserving unknown values."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROLE_FIELDS = ('Tesla driver', 'Tesla occupant', 'Other vehicle', 'Cyclists/ Peds')
CLAIMED = 'Autopilot claimed'
VERIFIED = 'Verified Tesla Autopilot Deaths'
BROAD = 'Verified Tesla Autopilot Deaths + All Deaths Reported to NHTSA SGO'
US_STATES = set('AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC'.split())


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def number(row, field):
    value = row[field].strip()
    return int(value) if value.isdigit() else None


def positive(row, field):
    value = number(row, field)
    return value is not None and value > 0


def field_summary(rows, field):
    confirmed = [row for row in rows if positive(row, field)]
    return {'positive_cases': len(confirmed), 'positive_case_share': len(confirmed) / len(rows),
            'numeric_sum': sum(number(row, field) for row in confirmed),
            'positive_value_distribution': dict(sorted(Counter(number(row, field) for row in confirmed).items())),
            'deaths_in_positive_cases': sum(int(row['Deaths']) for row in confirmed),
            'explicit_zero_cases': sum(number(row, field) == 0 for row in rows),
            'dash_cases': sum(row[field].strip() == '-' for row in rows),
            'blank_cases': sum(not row[field].strip() for row in rows),
            'other_unparsed_cases': sum(number(row, field) is None and row[field].strip() not in {'', '-'} for row in rows)}


def country(row):
    return {'Holland': 'Netherlands'}.get(row['Country'], row['Country']) or 'Unknown'


def state(row):
    if country(row) != 'USA':
        return 'Not recorded (outside USA)'
    value = row['State']
    return value if value in US_STATES else f'Unverified ({value})' if value not in {'', '-'} else 'Unknown'


def model(row):
    value = row['Model']
    if value in {'S', '3', 'X', 'Y'}:
        return f'Model {value}'
    if value in {'', '-'}:
        return 'Unknown'
    return f'Unverified code {value}'


def group_summary(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(function(row) for _, function in keys)].append(row)
    result = []
    for values, records in sorted(groups.items()):
        summary = {name: value for (name, _), value in zip(keys, values)}
        summary.update({'cases': len(records), 'deaths': sum(int(row['Deaths']) for row in records),
                        'claimed_positive_cases': sum(positive(row, CLAIMED) for row in records),
                        'verified_positive_cases': sum(positive(row, VERIFIED) for row in records),
                        'verified_deaths': sum(number(row, VERIFIED) or 0 for row in records),
                        'broader_reported_deaths': sum(number(row, BROAD) or 0 for row in records)})
        result.append(summary)
    return result


def write_table(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def create_figure(path, annual, countries, roles, autopilot):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    fig.suptitle('Tesla fatal-accident records | April 2013–January 2023', fontsize=18, fontweight='bold')
    years = [row['year'] for row in annual]
    ax = axes[0, 0]
    positions = list(range(len(years)))
    ax.bar([x - .18 for x in positions], [row['cases'] for row in annual], .36, label='Cases', color='#326fa8')
    ax.bar([x + .18 for x in positions], [row['deaths'] for row in annual], .36, label='Deaths', color='#1c9c94')
    ax.set_xticks(positions, years, rotation=45)
    ax.set_title('Annual counts (2023 is partial)')
    ax.set_ylabel('Recorded count')
    ax.legend(frameon=False)
    ax = axes[0, 1]
    top = sorted(countries, key=lambda row: row['cases'], reverse=True)[:7][::-1]
    bars = ax.barh([row['country'] for row in top], [row['cases'] for row in top], color='#326fa8')
    ax.bar_label(bars, padding=4, fontsize=9)
    ax.set_xlim(0, max(row['cases'] for row in top) * 1.18)
    ax.set_title('Countries with most recorded cases')
    ax.set_xlabel('Fatal-accident cases')
    ax = axes[1, 0]
    names = ['Tesla driver', 'Tesla occupant', 'Other vehicle field', 'Cyclists / pedestrians']
    bars = ax.barh(names[::-1], [roles[field]['numeric_sum'] for field in ROLE_FIELDS][::-1], color='#1c9c94')
    ax.bar_label(bars, padding=4, fontsize=9)
    ax.set_xlim(0, 150)
    ax.set_title('Recorded numeric casualty fields')
    ax.set_xlabel('Field total (12 deaths unallocated by the four fields)')
    ax = axes[1, 1]
    labels = ['Claimed field', 'Verified deaths', 'Verified + SGO']
    values = [autopilot[field]['positive_cases'] for field in (CLAIMED, VERIFIED, BROAD)]
    bars = ax.barh(labels[::-1], values[::-1], color='#775da6')
    ax.bar_label(bars, padding=4, fontsize=9)
    ax.set_xlim(0, 43)
    ax.set_title('Cases with positive Autopilot-related fields')
    ax.set_xlabel('Cases (categories overlap)')
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x' if ax != axes[0, 0] else 'y', alpha=.15)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=170, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--cleaned', type=Path, required=True)
    parser.add_argument('--stage1', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--figure', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(args.source.read_bytes()).hexdigest()
    assert source_hash == json.loads(args.stage1.read_text())['sources']['Tesla - Deaths.csv']['sha256']
    rows = read_csv(args.cleaned)
    with args.source.open(encoding='utf-8-sig', newline='') as stream:
        source_reader = csv.reader(stream)
        source_header = [value.strip() or f'unnamed_{i + 1}' for i, value in enumerate(next(source_reader))]
        raw = list(source_reader)
    assert len(raw) == 307 and len(rows) == 294
    assert {int(row['Case #']) for row in rows} == set(range(1, 295))
    for row in rows:
        original = raw[int(row['source_row']) - 2]
        assert all(row[name] == value.strip() for name, value in zip(source_header, original))
        assert row['analysis_year'] == row['date_iso'][:4]
    total_deaths = sum(int(row['Deaths']) for row in rows)
    assert total_deaths == 353
    roles = {field: field_summary(rows, field) for field in ROLE_FIELDS}
    autopilot = {field: field_summary(rows, field) for field in (CLAIMED, VERIFIED, BROAD)}
    role_mismatches = []
    for row in rows:
        recorded = sum(number(row, field) or 0 for field in ROLE_FIELDS)
        if recorded != int(row['Deaths']):
            role_mismatches.append({'case_id': row['Case #'], 'deaths': int(row['Deaths']), 'sum_recorded_role_values': recorded})
    year_key = ('year', lambda row: int(row['analysis_year']))
    date_key = ('date', lambda row: row['date_iso'])
    day_key = ('weekday', lambda row: date.fromisoformat(row['date_iso']).strftime('%A'))
    country_key, state_key = ('country', country), ('state', state)
    tables = {'annual': group_summary(rows, [year_key]), 'daily': group_summary(rows, [date_key]),
              'country': group_summary(rows, [country_key]), 'state': group_summary(rows, [country_key, state_key]),
              'year_country_state': group_summary(rows, [year_key, country_key, state_key]),
              'day_country_state': group_summary(rows, [date_key, country_key, state_key]),
              'weekday_country_state': group_summary(rows, [day_key, country_key, state_key]),
              'weekday': group_summary(rows, [day_key]), 'model': group_summary(rows, [('model', model)]),
              'autopilot_annual': group_summary(rows, [year_key]),
              'autopilot_model': group_summary(rows, [('model', model)])}
    for name, records in tables.items():
        assert sum(row['cases'] for row in records) == len(rows)
        assert sum(row['deaths'] for row in records) == total_deaths
        write_table(args.output / f'{name}.csv', records)
    case_fatalities = [{'case_id': row['Case #'], 'date': row['date_iso'], 'country': country(row), 'state': state(row),
                        'deaths': int(row['Deaths']), 'year_status': row['year_status']} for row in rows]
    write_table(args.output / 'case_fatalities.csv', case_fatalities)
    unflagged = [row for row in rows if row['year_status'] == 'agrees']
    sensitivity = group_summary(unflagged, [year_key])
    write_table(args.output / 'annual_excluding_flagged_dates.csv', sensitivity)
    membership = Counter((positive(row, CLAIMED), positive(row, VERIFIED), positive(row, BROAD)) for row in rows)
    overlap_rules = [({'claimed_positive': a, 'verified_positive': b, 'broader_positive': c, 'cases': count})
                     for (a, b, c), count in sorted(membership.items())]
    known_model_count = sum(row['Model'] in {'S', '3', 'X', 'Y'} for row in rows)
    report = {'dataset': {'source_sha256': source_hash, 'source_rows': len(raw), 'identified_cases': len(rows),
                         'excluded_non_case_rows': len(raw) - len(rows), 'deaths': total_deaths,
                         'first_date': min(row['date_iso'] for row in rows), 'last_date': max(row['date_iso'] for row in rows),
                         'date_year_flagged_cases': len(rows) - len(unflagged),
                         'deaths_per_accident_distribution': dict(sorted(Counter(int(row['Deaths']) for row in rows).items())),
                         'multiple_fatality_cases': sum(int(row['Deaths']) > 1 for row in rows),
                         'mean_deaths_per_case': total_deaths / len(rows)},
              'field_definitions': {'positive': 'numeric value > 0', 'missing': 'blank, dash, or unparsed; never confirmed zero',
                                    'country_normalization': 'Holland → Netherlands; raw country retained',
                                    'state_normalization': 'USA postal codes only; HA remains unverified; non-USA state not recorded',
                                    'year': 'calendar year derived from supplied Date; five disagreements flagged'},
              'casualty_roles': roles, 'role_field_reconciliation': {'role_numeric_total': sum(item['numeric_sum'] for item in roles.values()),
                  'unallocated_deaths': total_deaths - sum(item['numeric_sum'] for item in roles.values()),
                  'mismatch_cases': role_mismatches, 'combined_field': field_summary(rows, 'TSLA+cycl / peds')},
              'driver_or_occupant_and_cyclist_pedestrian_cases': sum((positive(row, 'Tesla driver') or positive(row, 'Tesla occupant')) and positive(row, 'Cyclists/ Peds') for row in rows),
              'occupant_positive_case_share': roles['Tesla occupant']['positive_case_share'],
              'driver_or_occupant_positive_cases': sum(positive(row, 'Tesla driver') or positive(row, 'Tesla occupant') for row in rows),
              'known_model_cases': known_model_count, 'unknown_or_unverified_model_cases': len(rows) - known_model_count,
              'autopilot': autopilot, 'autopilot_membership': overlap_rules,
              'verified_positive_without_numeric_claim': sum(positive(row, VERIFIED) and not positive(row, CLAIMED) for row in rows),
              'verified_positive_in_broad_field': sum(positive(row, VERIFIED) and positive(row, BROAD) for row in rows),
              'verified_death_counts_exceed_all_deaths': sum((number(row, VERIFIED) or 0) > int(row['Deaths']) for row in rows),
              'annual_excluding_flagged_dates': sensitivity,
              'daily_summary': {'distinct_recorded_dates': len(tables['daily']), 'maximum_cases_on_date': max(row['cases'] for row in tables['daily']),
                                'maximum_deaths_on_date': max(row['deaths'] for row in tables['daily'])},
              'tables': {name: tables[name] for name in ('annual', 'country', 'state', 'weekday', 'model')},
              'table_files': {name: f'{name}.csv' for name in tables},
              'case_fatalities_file': 'case_fatalities.csv',
              'limitations': ['Dataset contains reported fatal cases only; no total crashes, driving miles, fleet exposure, or comparable manual-driving condition.',
                              'Autopilot fields overlap and are dataset-coded; missing values do not demonstrate non-involvement.',
                              'The Other vehicle and Cyclists/Peds fields do not establish all collision events; positive counts are observed indicators in fatal cases.',
                              '2023 is partial and historical year/date discrepancies are not independently source-verified.']}
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    create_figure(args.figure, tables['annual'], tables['country'], roles, autopilot)
    print(f'Tesla analysis completed: {len(rows)} cases, {total_deaths} reported deaths; {args.report}')


if __name__ == '__main__':
    main()
