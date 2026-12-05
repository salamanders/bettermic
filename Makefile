CXX := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -pthread
DEBUG_CXXFLAGS := -O1 -g -std=c++17 -Wall -Wextra -pthread -fno-omit-frame-pointer -fsanitize=address,undefined
LDFLAGS := -lasound -pthread
DEBUG_LDFLAGS := -lasound -pthread -fsanitize=address,undefined

all: audio_core record_session

debug: audio_core_debug record_session_debug

audio_core: audio_core.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

record_session: record_session.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

audio_core_debug: audio_core.cpp
	$(CXX) $(DEBUG_CXXFLAGS) -o $@ $< $(DEBUG_LDFLAGS)

record_session_debug: record_session.cpp
	$(CXX) $(DEBUG_CXXFLAGS) -o $@ $< $(DEBUG_LDFLAGS)

clean:
	rm -f audio_core record_session audio_core_debug record_session_debug

.PHONY: all debug clean
