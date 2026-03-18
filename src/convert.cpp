#include "encoder.h"

int main() {
    if (!Embeddings::convert_vec_to_bin("data/wiki.vec",  // ваш .vec файл
                                         "data/vocab.txt",     // ваш словарь токенов
                                         "embeddings.bin")) {  // выходной бинарный файл
        std::cerr << "Conversion failed!" << std::endl;
        return 1;
    }
    return 0;
}
