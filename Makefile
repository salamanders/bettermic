CXX := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -pthread
LDFLAGS := -lasound -pthread

all: audio_core record_session

audio_core: audio_core.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

record_session: record_session.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f audio_core record_session

.PHONY: all clean
