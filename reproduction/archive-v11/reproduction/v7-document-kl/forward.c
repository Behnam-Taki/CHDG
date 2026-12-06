/* Scaled forward likelihood. A token emitted by a single POS collapses the
   filtering distribution to a point mass, which is common in the frozen banks. */
#include <math.h>
#include <stdint.h>

void forward(const int32_t *words, const int32_t *lengths, int sentences, int tags,
             const double *initial, const double *transition, const double *emission,
             const int32_t *singleton, const double *singleton_logp,
             const double *log_initial, const double *log_transition, double *scores) {
    int64_t position = 0;
    for (int s = 0; s < sentences; s++) {
        double state[tags], next[tags], score = 0;
        int previous_tag = -1;
        for (int t = 0; t < lengths[s]; t++) {
            const int word = words[position++];
            const int tag = singleton[word];
            if (tag >= 0) {
                if (t == 0) score += log_initial[tag];
                else if (previous_tag >= 0) score += log_transition[previous_tag * tags + tag];
                else {
                    double probability = 0;
                    for (int j = 0; j < tags; j++) probability += state[j] * transition[j * tags + tag];
                    score += log(probability);
                }
                score += singleton_logp[word];
            } else {
                double total = 0;
                for (int k = 0; k < tags; k++) {
                    double predicted = 0;
                    if (t == 0) predicted = initial[k];
                    else if (previous_tag >= 0) predicted = transition[previous_tag * tags + k];
                    else {
                        for (int j = 0; j < tags; j++) predicted += state[j] * transition[j * tags + k];
                    }
                    next[k] = predicted * emission[word * tags + k];
                    total += next[k];
                }
                score += log(total);
                for (int k = 0; k < tags; k++) state[k] = next[k] / total;
            }
            previous_tag = tag;
        }
        scores[s] = score;
    }
}
