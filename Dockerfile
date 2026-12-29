FROM --platform=$BUILDPLATFORM golang:1.27-alpine AS build
WORKDIR /src
COPY . .
ARG TARGETOS TARGETARCH VERSION=dev
RUN CGO_ENABLED=0 GOEXPERIMENT=simd GOOS=$TARGETOS GOARCH=$TARGETARCH go build -trimpath -ldflags "-s -w -X main.version=$VERSION" -o /out/receipt-please .
RUN mkdir -p /out/data
# The model comes along, so that the server starts without the internet.
RUN go run . fetch --folder /out/data

FROM scratch
COPY --from=build /out/receipt-please /receipt-please
COPY --from=build --chown=65532:65532 /out/data /data
COPY --from=build /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/
USER 65532:65532
EXPOSE 8080
ENTRYPOINT ["/receipt-please"]
CMD ["serve", "--folder", "/data", "--listen", ":8080"]
