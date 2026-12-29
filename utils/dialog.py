from PyQt6.QtWidgets import QMessageBox


def showErrorMessage(errorMessage: str) -> None:
    dialog = QMessageBox(QMessageBox.Icon.Critical, "Error", "An error occurred!")
    dialog.setInformativeText(errorMessage)
    dialog.exec()
