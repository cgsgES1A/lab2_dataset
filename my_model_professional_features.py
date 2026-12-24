import json
import re

import joblib
import numpy as np

from my_model_features import clean_text

FUNCTIONS = {
    'sales': r'sales|business development|account executive|revenue|продаж|коммерческ',
    'marketing': r'marketing|growth|brand|advertising|маркетинг|реклам',
    'people': r'human resources|\bhr\b|recruit|talent|people operations|кадр|персонал|найм',
    'finance': r'finance|financial|accounting|\bcfo\b|investment|финанс|бухгалтер|инвестиц',
    'engineering': r'engineering|engineer|developer|software|\bcto\b|разработ|инженер',
    'data': r'data scien|analytics|analyst|machine learning|artificial intelligence|\bai\b|данных|аналитик',
    'product': r'product management|product manager|product owner|\bcpo\b|продукт',
    'operations': r'operations|supply chain|logistics|procurement|\bcoo\b|логист|закуп',
    'support': r'customer success|customer support|customer service|client service|поддержк',
    'legal': r'legal|lawyer|attorney|compliance|юрист|правов',
    'design': r'design|\bux\b|\bui\b|creative|дизайн',
    'leadership': r'founder|co-founder|chief executive|\bceo\b|president|owner|основател|генеральн',
}
INDUSTRIES = {
    'software': r'software|\bsaas\b|information technology|cloud|программ|информационн',
    'finance': r'bank|fintech|financial services|insurance|банк|страхован',
    'health': r'health|medical|pharma|biotech|медицин|здравоохран',
    'retail': r'retail|e-commerce|ecommerce|consumer goods|рознич|торговл',
    'manufacturing': r'manufactur|industrial|automotive|производ|промышлен',
    'education': r'education|university|e-learning|edtech|образован|обучен',
    'consulting': r'consulting|consultancy|professional services|консалтинг',
    'media': r'media|advertising|publishing|entertainment|медиа|реклам',
    'property': r'real estate|construction|property|недвижим|строител',
    'transport': r'transport|logistics|supply chain|логист|транспорт',
}
SKILLS = {
    'crm': r'\bcrm\b|salesforce|hubspot',
    'sales': r'prospecting|lead generation|outbound|sales enablement|лидогенерац',
    'marketing': r'\bseo\b|\bsem\b|digital marketing|content marketing|маркетинг',
    'advertising': r'\bppc\b|paid media|google ads|facebook ads|performance marketing',
    'analytics': r'analytics|\bsql\b|tableau|power bi|business intelligence|аналитик',
    'ai': r'machine learning|artificial intelligence|\bai\b|\bllm\b|deep learning|машинн',
    'coding': r'python|javascript|typescript|\bjava\b|\bc\+\+|\bc#|software development',
    'cloud': r'\baws\b|azure|google cloud|devops|kubernetes|cloud computing',
    'security': r'cybersecurity|information security|penetration testing|безопасност',
    'management': r'project management|agile|scrum|\bpmp\b|управление проект',
    'product': r'product strategy|product management|product discovery|roadmap',
    'recruiting': r'recruit|talent acquisition|sourcing|подбор персонала',
    'finance': r'financial model|accounting|valuation|budgeting|бюджет|бухгалтер',
    'design': r'figma|user experience|user interface|\bux\b|\bui\b|graphic design',
    'operations': r'process improvement|supply chain|procurement|six sigma|lean manufacturing',
    'research': r'research|experimentation|a/b testing|исследован',
}
SENIORITY = {
    'executive': r'\bceo\b|\bcto\b|\bcfo\b|\bcoo\b|\bcmo\b|\bcpo\b|chief|founder|president|основател|генеральн',
    'director': r'director|\bvp\b|vice president|head of|директор|руководител',
    'manager': r'manager|team lead|менеджер|начальник',
    'senior': r'senior|principal|staff engineer|ведущий|старший',
    'junior': r'junior|intern|student|graduate|стажер|студент',
}


def indicators(text, patterns):
    text = re.sub(r'⟨[^⟩]*⟩', ' ', clean_text(text)).lower()
    return np.array([bool(re.search(pattern, text)) for pattern in patterns.values()], dtype=float)


def inputs(bundle, data, output):
    path = output / 'professional_inputs.joblib'
    if path.exists():
        result = joblib.load(path)
        assert result['pair_order'] == bundle['pairs']['pair'].tolist()
        return result
    profiles, texts, lookup = {}, [], {}

    def add(text):
        text = clean_text(text).strip()
        if not re.sub(r'⟨[^⟩]*⟩', '', text).strip():
            return None
        if text not in lookup:
            lookup[text] = len(texts)
            texts.append(text)
        return lookup[text]

    for person in bundle['pairs']['person'].unique():
        file = data / 'authors' / f'{person}.json'
        profile = json.loads(file.read_text(encoding='utf-8')) if file.exists() else {}
        positions = profile.get('fullPositions') or profile.get('position') or []
        skills = [entry.get('name', '') if isinstance(entry, dict) else str(entry) for entry in profile.get('skills') or []]
        titles = '\n'.join(str(entry.get('title') or '') for entry in positions)
        industries = '\n'.join(str(entry.get('companyIndustry') or '') for entry in positions)
        experience = ['\n'.join(str(entry.get(field) or '') for field in ['title', 'companyIndustry', 'description']) for entry in positions]
        about = str(profile.get('summary') or '')
        fragments = {name: [] for name in ['experience', 'about']}
        for name, items in [('experience', experience),
                            ('about', [part.strip() for part in re.split(r'\n+', about) if part.strip()])]:
            for text in items:
                index = add(text)
                if index is not None and index not in fragments[name]:
                    fragments[name].append(index)
        content = '\n'.join([str(profile.get('headline') or ''), about, *experience, *skills])
        profiles[person] = dict(headline=str(profile.get('headline') or ''),
            skill_bits=indicators(content, SKILLS), function_bits=indicators(titles, FUNCTIONS),
            industry_bits=indicators(industries, INDUSTRIES), fragments=fragments,
            presence=[bool(profile), bool(positions), bool(skills), bool(about), any(entry.get('description') for entry in positions)])
    person_rows = []
    for row in bundle['pairs'].itertuples():
        p = profiles[row.person]
        title = clean_text(row.lead_title) + '\n' + p['headline']
        function = indicators(title, FUNCTIONS)
        seniority = indicators(title, SENIORITY)
        industry = np.maximum(p['industry_bits'], indicators(row.lead_industry, INDUSTRIES))
        person_rows.append(np.r_[function, p['function_bits'], industry, p['skill_bits'], seniority, p['presence']])
    result = dict(texts=texts, profiles=profiles, roles=np.array(person_rows, dtype=np.float32),
        pair_order=bundle['pairs']['pair'].tolist())
    joblib.dump(result, path)
    return result


def role_matches(bank):
    from functools import lru_cache

    @lru_cache(None)
    def tokens(text):
        text = re.sub('⟨[^⟩]+⟩', ' ', text.lower())
        return set(re.findall(r'[^\W_]{2,}', text)) - {'of', 'and', 'for', 'the', 'at', 'in', 'on', 'to', 'with'}

    @lru_cache(None)
    def title_fields(text):
        return tokens(text), set(np.flatnonzero(indicators(text, FUNCTIONS))), set(np.flatnonzero(indicators(text, SENIORITY)))

    def best(source, targets):
        return max((len(source & t) / np.sqrt(len(source) * len(t)) for t in targets if source and t), default=np.nan)

    def positions(person):
        path = bank.args.data / 'authors' / f'{person}.json'
        profile = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        sections = [[], []]
        for job in profile.get('fullPositions') or profile.get('position') or []:
            past = bool((job.get('end') or {}).get('year'))
            sections[past].append((*title_fields(str(job.get('title') or '')), tokens(str(job.get('companyIndustry') or ''))))
        return sections

    jobs = {person: positions(person) for person in bank.pairs.person.unique()}
    match = np.einsum('ij,ij->i', bank.embeddings['message'], bank.embeddings['profile'])
    result = []
    for i, row in enumerate(bank.pairs.itertuples()):
        lead = (*title_fields(row.lead_title), tokens(row.lead_industry))
        message = tokens(bank.bundle['messages'][i])
        values = []
        for section in jobs[row.person]:
            for k, field in enumerate(lead):
                values.append(best(field, [job[k] for job in section]))
            values.append(best(message, [job[0] for job in section]))
        values.extend([best(message, [lead[0]]), match[i]])
        result.append(values)
    return np.array(result)
