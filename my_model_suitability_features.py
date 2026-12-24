import json
import re

import joblib
import numpy as np

from my_model_features import clean_text
from my_model_professional_features import FUNCTIONS, indicators

ROLES = dict(FUNCTIONS)
ROLES.update(
    marketing=r'market(?:ing|er)|brand|advertis|paid media|media (?:planner|planning|director|lead)|content (?:team|lead|strateg|executive)|digital (?:activation|director|marketing)|social (?:media|director)|communications|маркетинг|реклам',
    engineering=r'engineer|developer|\bcto\b|software architect|разработчик|инженер',
    data=r'data (?:scien|analy|engineer)|\banalyst\b|analytics (?:manager|director|lead|head)|machine learning (?:engineer|research)|аналитик',
    leadership=r'founder|chief executive|\bceo\b|(?<!vice )\bpresident\b|(?<!product )\bowner\b|managing director|general manager|основател|генеральн',
    accounts=r'account (?:director|manager|lead)|client (?:partner|director|lead|services)',
    strategy=r'strategist|strategy (?:director|lead|head|manager)|head of strategy|стратег',
)
TASKS = {
    'media': r'paid media|media (?:plan|buy|activit)|advertis|performance.driven|performance market|\bppc\b|\bads\b|медиаплан|реклам',
    'audience': r'audience|consumer|social media|social listen|target(?:ing)?\b|аудитор',
    'content': r'content|creator|creative|storytell|communications|контент',
    'research': r'competitor|competition|research|insight|market intelligence|category context|pitch|brief|strategy|strategies|исследован',
    'analytics': r'analytic|measurement|dashboard|reporting|data.driven|\bsql\b|анализ|аналитик',
    'sales': r'\bcrm\b|sales|lead generation|prospecting|business development|продаж',
    'people': r'hiring|recruit|talent acquisition|human resources|\bhr\b|найм|кадр',
    'technology': r'genai|generative ai|artificial intelligence|machine learning|\bai\b|automation|software development|автоматизац',
    'finance': r'accounting|financial|budget|investment|supply chain|procurement|финанс|бюджет',
}


def plain(text):
    return re.sub(r'⟨[^⟩]*⟩', ' ', clean_text(text)).lower()


def role_bits(text):
    return indicators(re.sub(r'\bvice[-\s]+president\b', 'vp', plain(text)), ROLES)


def offer_text(text):
    parts = re.split(r'[\n.!?]+', plain(text))
    selected = [part.strip() for part in parts if indicators(part, TASKS).any()]
    return '. '.join(selected)


def fixed_inputs(bank):
    path = bank.args.correction_cache / 'suitability_inputs.joblib'
    if path.exists():
        result = joblib.load(path)
        assert result['pair_order'] == bank.pairs['pair'].tolist()
        return result['quality']
    texts = bank.professional['texts']
    sources = bank.professional['profiles']
    people = {}
    for person in bank.pairs['person'].unique():
        source = bank.args.data / 'authors' / f'{person}.json'
        raw = json.loads(source.read_text(encoding='utf-8')) if source.exists() else {}
        skills = '; '.join(str(item.get('name') or '') if isinstance(item, dict) else str(item) for item in raw.get('skills') or [])
        p = sources[person]
        past = '\n'.join(texts[i] for i in p['fragments']['experience'])
        about = '\n'.join(texts[i] for i in p['fragments']['about'])
        people[person] = dict(skills=skills, past=past, about=about)
    qualities = []
    for i, row in enumerate(bank.pairs.itertuples()):
        p, source = people[row.person], sources[row.person]
        title = plain(row.lead_title)
        if not title.strip():
            title = plain(source['headline']).split('|')[0].split('\n')[0]
        current = role_bits(title)
        query = offer_text(bank.bundle['messages'][i])
        tasks = indicators(query, TASKS)
        counts = [len(re.findall(r'\b\w{2,}\b', plain(value))) for value in [title, p['skills'], p['past'], query]]
        presence = [bool(title.strip()), bool(current.any()), bool(counts[1]), bool(counts[2]), bool(plain(p['about']).strip())]
        source_quality = (.45 * presence[1] + .25 * presence[2] + .2 * presence[3] + .1 * presence[4]) / max(1, current.sum() / 2)
        offer_quality = min(counts[3] / 30, 1) * min(tasks.sum(), 1)
        raw = bank.bundle['messages'][i]
        tag_length = sum(len(tag) for tag in re.findall(r'⟨[^⟩]*⟩', raw))
        qualities.append([*presence, sum(presence[i] for i in [0, 2, 3, 4]), current.sum(), *np.log1p(counts), tasks.sum(),
                          len(query) / max(len(plain(raw)), 1), tag_length / max(len(raw), 1), source_quality, offer_quality])
    result = dict(quality=np.array(qualities, dtype=np.float32), pair_order=bank.pairs['pair'].tolist())
    joblib.dump(result, path)
    return result['quality']
