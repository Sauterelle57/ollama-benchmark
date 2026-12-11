FROM node:22-slim

WORKDIR /opt/benchmark

COPY package.json ./

RUN npm install --no-audit --no-fund \
    && npm cache clean --force