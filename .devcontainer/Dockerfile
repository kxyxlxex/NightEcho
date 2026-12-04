FROM mcr.microsoft.com/devcontainers/python:1-3.12-bookworm
# the base image ships a yarn apt source whose signing key is missing, which breaks
# apt-get update for every dev container feature; node and yarn are not needed here
RUN rm -f /etc/apt/sources.list.d/yarn.list
