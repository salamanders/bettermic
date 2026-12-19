CXX := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -pthread
DEBUG_CXXFLAGS := -O1 -g -std=c++17 -Wall -Wextra -pthread -fno-omit-frame-pointer -fsanitize=address,undefined
LDFLAGS := -lasound -pthread
DEBUG_LDFLAGS := -lasound -pthread -fsanitize=address,undefined

all: record_session

debug: record_session_debug

record_session: record_session.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

record_session_debug: record_session.cpp
	$(CXX) $(DEBUG_CXXFLAGS) -o $@ $< $(DEBUG_LDFLAGS)

clean:
	rm -f record_session record_session_debug

.PHONY: all debug clean
