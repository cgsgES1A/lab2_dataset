import numpy as np


def neighbour_values(query, reference, labels, prior, sizes):
    result = np.full((len(query), 9), np.nan)
    result[:, :3] = prior
    result[:, 8] = 0
    if not len(reference):
        return result
    maximum = min(max(sizes), len(reference))
    for start in range(0, len(query), 256):
        block = query[start:start + 256]
        valid = np.linalg.norm(block, axis=1) > 0
        similarity = block @ reference.T
        nearest = np.argpartition(-similarity, maximum - 1, axis=1)[:, :maximum]
        scores = np.take_along_axis(similarity, nearest, axis=1)
        order = np.argsort(-scores, axis=1, kind='stable')
        nearest = np.take_along_axis(nearest, order, axis=1)
        scores = np.take_along_axis(scores, order, axis=1)
        values = result[start:start + len(block)]
        for column, size in enumerate(sizes):
            n = min(size, maximum)
            weights = np.maximum(scores[:, :n], 0) ** 2
            values[:, column] = ((weights * labels[nearest[:, :n]]).sum(axis=1) + 5 * prior) / (weights.sum(axis=1) + 5)
        values[:, 3] = scores[:, 0]
        values[:, 4] = scores[:, :min(20, maximum)].mean(axis=1)
        if np.any(labels > 0):
            values[:, 5] = similarity[:, labels > 0].max(axis=1)
        if np.any(labels == 0):
            values[:, 6] = similarity[:, labels == 0].max(axis=1)
        values[:, 7] = values[:, 5] - values[:, 6]
        values[:, 8] = np.log1p(len(reference))
        values[~valid, :3] = prior
        values[~valid, 3:8] = np.nan
        values[~valid, 8] = 0
    return result


class Neighbours:
    def fit(self, pairs, vectors):
        self.fit_people = sorted(set(pairs['person']))
        self.prior = float(pairs['label'].mean())
        self.references = pairs[['person', 'campaign', 'label']].reset_index(drop=True).copy()
        self.vectors = np.asarray(vectors, dtype=np.float32)
        first = self.references.drop_duplicates('person').index.to_numpy()
        self.global_vectors = self.vectors[first]
        average = self.references.groupby('person')['label'].mean()
        self.global_labels = average.loc[self.references.iloc[first]['person']].to_numpy()
        valid = np.linalg.norm(self.global_vectors, axis=1) > 0
        self.global_vectors = self.global_vectors[valid]
        self.global_labels = self.global_labels[valid]
        return self

    def transform(self, pairs, vectors):
        assert not set(pairs['person']) & set(self.fit_people)
        query = pairs[['person', 'campaign']].reset_index(drop=True)
        first = query.drop_duplicates('person').index.to_numpy()
        unique = neighbour_values(vectors[first], self.global_vectors, self.global_labels, self.prior, [20, 50, 100])
        positions = dict(zip(query.iloc[first]['person'], range(len(first))))
        global_values = unique[[positions[person] for person in query['person']]]
        local_values = np.full((len(query), 9), np.nan)
        for campaign, indices in query.groupby('campaign', sort=False).indices.items():
            refs = np.flatnonzero(self.references['campaign'].to_numpy() == campaign)
            valid = np.linalg.norm(self.vectors[refs], axis=1) > 0
            refs = refs[valid]
            labels = self.references.iloc[refs]['label'].to_numpy()
            prior = float(labels.mean()) if len(labels) else self.prior
            local_values[indices] = neighbour_values(vectors[indices], self.vectors[refs], labels, prior, [5, 20, 50])
        return np.column_stack([global_values, local_values]).astype(np.float32)
