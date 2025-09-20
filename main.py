import numpy as np
import matplotlib.pyplot as plt
from utils import preprocess, create_co_matrix, cos_similarity, most_similar, ppmi

text = 'You say goodbye and I say hello.'
corpus, word_to_id, id_to_word = preprocess(text)
vocabulary_size = len(word_to_id)
C = create_co_matrix(corpus, vocabulary_size)
W = ppmi(C, verbose=True)

print('co-occurrence matrix')
print(C)
print('-' * 50)
print('PPMI')
print(W)

# SVD
U, S, V = np.linalg.svd(W)
print(C[0])
print(W[0])
print(U[0])

for word, word_id in word_to_id.items():
  plt.annotate(word, (U[word_id, 0], U[word_id, 1]))
plt.scatter(U[:, 0], U[:, 1], alpha=0.5)
plt.show()