import numpy as np

def preprocess(text: str):
  """英語の文章からコーパスを作成する関数"""
  text = text.lower()
  text = text.replace('.', ' .')
  words = text.split(' ')

  word_to_id = {}
  id_to_word = {}
  for word in words:
    if word not in word_to_id:
      new_id = len(word_to_id)
      word_to_id[word] = new_id
      id_to_word[new_id] = word

  corpus = np.array([word_to_id[w] for w in words])

  return corpus, word_to_id, id_to_word


def create_co_matrix(corpus, vocabulary_size, window_size = 1):
  """コーパスから共起行列を作成する関数"""
  corpus_size = len(corpus)
  co_matrix = np.zeros((vocabulary_size, vocabulary_size), dtype=np.int32)

  for idx, word_id in enumerate(corpus):
    for i in range(1, window_size + 1):
      left_idx = idx - i
      right_idx = idx + i

      if left_idx >= 0:
        left_word_id = corpus[left_idx]
        co_matrix[word_id, left_word_id] += 1

      if right_idx < corpus_size:
        right_word_id = corpus[right_idx]
        co_matrix[word_id, right_word_id] += 1
  
  return co_matrix


def cos_similarity(x, y, eps=1e-8):
  """コサイン類似度を計算する関数"""
  nx = x / (np.sqrt(np.sum(x ** 2)) + eps)
  ny = y / (np.sqrt(np.sum(y ** 2)) + eps)

  return np.dot(nx, ny)


def most_similar(query, word_to_id, id_to_ward, word_matrix, top = 5):
  if query not in word_to_id:
    print(f"{query} is not found")
    return
  
  print("\n[query]" + query)
  query_id = word_to_id[query]
  query_vector = word_matrix[query_id]

  vocabulary_size = len(id_to_ward)
  similarity = np.zeros(vocabulary_size)
  for i in range(vocabulary_size):
    similarity[i] = cos_similarity(word_matrix[i], query_vector)
  
  count = 0
  for i in (-1 * similarity).argsort():
    if id_to_ward[i] == query:
      continue
    print(f"{id_to_ward[i]}: {similarity[i]}")

    count += 1
    if count >= top:
      return


def ppmi(C, verbose=False, eps=1e-8):
  M = np.zeros_like(C, dtype=np.float32)
  N = np.sum(C)
  S = np.sum(C, axis=1)

  # 進行状況を確かめるためだけに使用する
  total = C.shape[0] * C.shape[1]
  cnt = 0

  for i in range(C.shape[0]):
    for j in range(C.shape[1]):
      pmi = np.log2(C[i, j] * N / (S[j] * S[i]) + eps)
      M[i, j] = max(0, pmi)

      if verbose:
        cnt += 1
        if cnt % (total//100 + 1) == 0:
          print(f"{100*cnt/total} done")
  
  return M
