def heapify(arr, n, i):
    """维护以 i 为根的大顶堆堆性质。n 为堆的有效大小。"""
    largest = i
    left = 2 * i + 1
    right = 2 * i + 2

    if left < n and arr[left] > arr[largest]:
        largest = left
    if right < n and arr[right] > arr[largest]:
        largest = right

    if largest != i:
        arr[i], arr[largest] = arr[largest], arr[i]
        heapify(arr, n, largest)


def heap_sort(arr):
    """堆排序（原地，升序）。"""
    n = len(arr)

    # 建堆：从最后一个非叶子节点开始，自底向上调整
    for i in range(n // 2 - 1, -1, -1):
        heapify(arr, n, i)

    # 逐个取出堆顶（最大值）放到末尾
    for i in range(n - 1, 0, -1):
        arr[i], arr[0] = arr[0], arr[i]
        heapify(arr, i, 0)

    return arr


if __name__ == "__main__":
    data = [3, 1, 4, 1, 5, 9, 2, 6]
    print("排序前:", data)
    heap_sort(data)
    print("排序后:", data)