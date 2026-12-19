CXX := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -pthread
DEBUG_CXXFLAGS := -O1 -g -std=c++17 -Wall -Wextra -pthread -fno-omit-frame-pointer -fsanitize=address,undefined
LDFLAGS := -lasound -pthread
DEBUG_LDFLAGS := -lasound -pthread -fsanitize=address,undefined

all: audio_core

debug: audio_core_debug

audio_core: audio_core.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

audio_core_debug: audio_core.cpp
	$(CXX) $(DEBUG_CXXFLAGS) -o $@ $< $(DEBUG_LDFLAGS)

clean:
	rm -f audio_core audio_core_debug

.PHONY: all debug clean
