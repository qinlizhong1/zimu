class PluginRegistry:
    def __init__(self) -> None:
        self._plugins: dict[type, dict[str, type]] = {}
        self._defaults: dict[type, str] = {}

    def register(self, interface: type, name: str, implementation: type, default: bool = False) -> None:
        if interface not in self._plugins:
            self._plugins[interface] = {}
        self._plugins[interface][name] = implementation
        if default:
            self._defaults[interface] = name

    def get(self, interface: type, name: str) -> type | None:
        return self._plugins.get(interface, {}).get(name)

    def get_default(self, interface: type) -> type | None:
        default_name = self._defaults.get(interface)
        if default_name:
            return self._plugins[interface][default_name]
        names = self._plugins.get(interface, {})
        return next(iter(names.values()), None) if names else None

    def list_names(self, interface: type) -> list[str]:
        return list(self._plugins.get(interface, {}).keys())
